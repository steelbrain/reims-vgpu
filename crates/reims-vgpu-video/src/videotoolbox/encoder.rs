//! A VideoToolbox compression session of one stream on the host's hardware encoder
//! ([`Encoder`]), made with the properties a guest's paravirtual encoder session set
//! ([`EncoderConfig`], given back to VideoToolbox as [`properties_of`] names them), its source
//! frames written into pixel buffers of the session's own pool ([`FrameBuffer`], IOSurfaces), and
//! its samples ([`Sample`]) as VideoToolbox gives them. What the host's hardware encodes is
//! VideoToolbox's own answer ([`encoder_offers`]).
//!
//! - **The hardware alone**: the session requires the hardware encoder
//!   (`kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder`), and is refused where
//!   the host has none for the stream.
//! - **No frame held back**: the session reorders no frames (`AllowFrameReordering` false) and,
//!   where it takes it, holds none (`MaxFrameDelayCount` 0), whatever the guest set, so each
//!   frame's sample comes out without another frame going in. A guest that allows reordering
//!   gets a stream of I and P pictures, as the NVENC arm gives one. A session that
//!   refuses `MaxFrameDelayCount` 0 (`kVTPropertyNotSupportedErr`) is made without it: the M3
//!   Max's hardware H.264 and HEVC sessions list the property as supported and refuse 0 (-12900,
//!   macOS 27.0.1, **measured**, potluck jobs m3-max-85189 and m3-max-85229).
//! - **Up to three frames are under way** ([`UNDER_WAY`]): [`Encoder::encode`] gives VideoToolbox
//!   a frame while two are out, and returns what came out meanwhile; the rest is taken as it comes
//!   ([`Encoder::come_out`], [`Encoder::rings`]) or at the flush, always in VideoToolbox's order.
//!   The hardware takes one while it codes another. On the M3 Max, of 180 frames offered at 60 a
//!   second, one at a time left out 34 to 58 at 3840x2160 and 2 to 12 at 1920x1080, two at a time
//!   up to 4, and three none; and with three a frame came out no later after it went in (p50 17.7
//!   to 18.8 ms at 3840x2160, against 17.8 to 23.1 with one; **measured**, macOS 27.0.1, H.264
//!   High and HEVC Main, two runs each, the Mac busy, potluck job m3-max-112722).
//!   A guest that set `MaxFrameDelayCount` has no more than that many frames out as a call
//!   returns, as the property says: at 0, each frame's output comes in its own call.
//! - **A sample** is VideoToolbox's own: its NAL units behind four-byte lengths, its times, its
//!   sync and dependency attachments, and the configuration record (`avcC`, `hvcC`) of its format
//!   description, given with the first sample and the first after it changes.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::ptr;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use crate::codec::encode::{Codec as EncodeCodec, InputFormat, Profile, RateControl};
use crate::core::fourcc::FourCc;
use crate::core::runtime::{Bell, Runtime};
use crate::core::sync::Mutex;
use crate::paravirt::encoder::{
    auto_level_profile, colour_names, entropy_name, profile_level_name,
};
use crate::paravirt::{EncoderConfig, Ready};

use super::decoder::Surface;
use super::{
    Cf, Codec, VtError, array, bytes_of, checked, dictionary, ffi, flag_in, number, number_f64,
    number_i64, string, text_of,
};

/// The most frames VideoToolbox is given before the first of them is out (module doc).
const UNDER_WAY: usize = 3;

/// How long [`Encoder::encode`] waits for VideoToolbox's output of the frames it took, and an
/// encoder's end for that of the frames still out: past it, the frames still out come with a
/// later call's.
const OUTPUT_WAIT: Duration = Duration::from_secs(2);

/// A compression property the session is given (module doc).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Key {
    ProfileLevel,
    AverageBitRate,
    DataRateLimits,
    ConstantBitRate,
    Quality,
    MaxKeyFrameInterval,
    MaxKeyFrameIntervalDuration,
    AllowFrameReordering,
    MaxFrameDelayCount,
    ExpectedFrameRate,
    H264EntropyMode,
    ColorPrimaries,
    TransferFunction,
    YCbCrMatrix,
    PixelAspectRatio,
}

impl Key {
    /// Its `kVTCompressionPropertyKey_*` constant.
    fn constant(self) -> ffi::CFStringRef {
        // SAFETY: reads of VideoToolbox's constant keys, which live for the process.
        unsafe {
            match self {
                Self::ProfileLevel => ffi::kVTCompressionPropertyKey_ProfileLevel,
                Self::AverageBitRate => ffi::kVTCompressionPropertyKey_AverageBitRate,
                Self::DataRateLimits => ffi::kVTCompressionPropertyKey_DataRateLimits,
                Self::ConstantBitRate => ffi::kVTCompressionPropertyKey_ConstantBitRate,
                Self::Quality => ffi::kVTCompressionPropertyKey_Quality,
                Self::MaxKeyFrameInterval => ffi::kVTCompressionPropertyKey_MaxKeyFrameInterval,
                Self::MaxKeyFrameIntervalDuration => {
                    ffi::kVTCompressionPropertyKey_MaxKeyFrameIntervalDuration
                }
                Self::AllowFrameReordering => ffi::kVTCompressionPropertyKey_AllowFrameReordering,
                Self::MaxFrameDelayCount => ffi::kVTCompressionPropertyKey_MaxFrameDelayCount,
                Self::ExpectedFrameRate => ffi::kVTCompressionPropertyKey_ExpectedFrameRate,
                Self::H264EntropyMode => ffi::kVTCompressionPropertyKey_H264EntropyMode,
                Self::ColorPrimaries => ffi::kVTCompressionPropertyKey_ColorPrimaries,
                Self::TransferFunction => ffi::kVTCompressionPropertyKey_TransferFunction,
                Self::YCbCrMatrix => ffi::kVTCompressionPropertyKey_YCbCrMatrix,
                Self::PixelAspectRatio => ffi::kVTCompressionPropertyKey_PixelAspectRatio,
            }
        }
    }

    /// The call that sets it, as an error names it.
    fn call(self) -> &'static str {
        match self {
            Self::ProfileLevel => "VTSessionSetProperty(ProfileLevel)",
            Self::AverageBitRate => "VTSessionSetProperty(AverageBitRate)",
            Self::DataRateLimits => "VTSessionSetProperty(DataRateLimits)",
            Self::ConstantBitRate => "VTSessionSetProperty(ConstantBitRate)",
            Self::Quality => "VTSessionSetProperty(Quality)",
            Self::MaxKeyFrameInterval => "VTSessionSetProperty(MaxKeyFrameInterval)",
            Self::MaxKeyFrameIntervalDuration => {
                "VTSessionSetProperty(MaxKeyFrameIntervalDuration)"
            }
            Self::AllowFrameReordering => "VTSessionSetProperty(AllowFrameReordering)",
            Self::MaxFrameDelayCount => "VTSessionSetProperty(MaxFrameDelayCount)",
            Self::ExpectedFrameRate => "VTSessionSetProperty(ExpectedFrameRate)",
            Self::H264EntropyMode => "VTSessionSetProperty(H264EntropyMode)",
            Self::ColorPrimaries => "VTSessionSetProperty(ColorPrimaries)",
            Self::TransferFunction => "VTSessionSetProperty(TransferFunction)",
            Self::YCbCrMatrix => "VTSessionSetProperty(YCbCrMatrix)",
            Self::PixelAspectRatio => "VTSessionSetProperty(PixelAspectRatio)",
        }
    }
}

/// A property's value.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Value {
    Text(String),
    Integer(i64),
    Real(f64),
    Flag(bool),
    /// `DataRateLimits`' one pair: bytes, then seconds.
    Limit {
        bytes: f64,
        seconds: f64,
    },
    /// `PixelAspectRatio`'s horizontal and vertical spacing.
    Spacings(u16, u16),
}

impl Value {
    /// The CoreFoundation object of it.
    fn object(&self) -> Result<Cf, VtError> {
        match self {
            Self::Text(text) => string(text),
            Self::Integer(n) => number_i64(*n),
            Self::Real(x) => number_f64(*x),
            Self::Flag(flag) => {
                // SAFETY: reads of CoreFoundation's constant booleans, which live for the
                // process, retained for the `Cf` to release.
                let object = unsafe {
                    match flag {
                        true => ffi::kCFBooleanTrue,
                        false => ffi::kCFBooleanFalse,
                    }
                };
                // SAFETY: a live constant.
                unsafe { Cf::retained(object) }.ok_or(VtError::new("kCFBoolean", -1))
            }
            Self::Limit { bytes, seconds } => {
                let (bytes, seconds) = (number_f64(*bytes)?, number_f64(*seconds)?);
                array(&[&bytes, &seconds])
            }
            Self::Spacings(horizontal, vertical) => {
                let across = (
                    string("HorizontalSpacing")?,
                    number(i32::from(*horizontal))?,
                );
                let down = (string("VerticalSpacing")?, number(i32::from(*vertical))?);
                let pairs = [&across, &down].map(|(key, value)| (key.as_ptr(), value.as_ptr()));
                dictionary(&pairs)
            }
        }
    }
}

/// The properties a stream of `config` is made with: the profile and level, no frame reordered
/// or held back (module doc), the entropy coder, colour and pixel aspect ratio the guest set, then
/// its rate
/// ([`rate_properties`]) and timing ([`timing_properties`]).
pub(crate) fn properties_of(config: &EncoderConfig) -> Vec<(Key, Value)> {
    let s = &config.settings;
    let mut properties = vec![
        (
            Key::ProfileLevel,
            Value::Text(profile_level_name(s.profile, s.level)),
        ),
        (Key::AllowFrameReordering, Value::Flag(false)),
        (Key::MaxFrameDelayCount, Value::Integer(0)),
    ];
    if s.profile.codec() == EncodeCodec::H264 && s.entropy.is_some() {
        properties.push((
            Key::H264EntropyMode,
            Value::Text(entropy_name(s.h264_entropy()).to_owned()),
        ));
    }
    if let Some(colour) = s.colour {
        let keys = [Key::ColorPrimaries, Key::TransferFunction, Key::YCbCrMatrix];
        for (key, name) in keys.into_iter().zip(colour_names(colour)) {
            if let Some(name) = name {
                properties.push((key, Value::Text(name.to_owned())));
            }
        }
    }
    if let Some((horizontal, vertical)) = s.sample_aspect_ratio {
        properties.push((Key::PixelAspectRatio, Value::Spacings(horizontal, vertical)));
    }
    properties.extend(rate_properties(config));
    properties.extend(timing_properties(config));
    properties
}

/// The rate properties of `config`: a `Quality` alone for the constant QP it makes; else the
/// average bitrate, with the peak and its window as `DataRateLimits` where the guest held the
/// stream to them, and its `Quality` where it set one; a constant bitrate as `ConstantBitRate`.
pub(crate) fn rate_properties(config: &EncoderConfig) -> Vec<(Key, Value)> {
    let s = &config.settings;
    let quality = config
        .quality
        .map(|q| (Key::Quality, Value::Real(f64::from(q))));
    match s.rate_control {
        RateControl::ConstantQp { .. } => quality.into_iter().collect(),
        RateControl::ConstantBitRate { bits_per_second } => vec![(
            Key::ConstantBitRate,
            Value::Integer(i64::from(bits_per_second)),
        )],
        RateControl::VariableBitRate {
            average_bits_per_second,
            peak_bits_per_second,
        }
        | RateControl::QualityVariableBitRate {
            average_bits_per_second,
            peak_bits_per_second,
            ..
        } => {
            let mut properties = vec![(
                Key::AverageBitRate,
                Value::Integer(i64::from(average_bits_per_second)),
            )];
            if s.hard_limit {
                let seconds = f64::from(s.buffer_milliseconds) / 1000.0;
                properties.push((
                    Key::DataRateLimits,
                    Value::Limit {
                        bytes: f64::from(peak_bits_per_second) / 8.0 * seconds,
                        seconds,
                    },
                ));
            }
            properties.extend(quality);
            properties
        }
    }
}

/// The timing properties of `config`: its frame rate, and its key-frame interval in frames and
/// in seconds, 0 for none.
pub(crate) fn timing_properties(config: &EncoderConfig) -> Vec<(Key, Value)> {
    let s = &config.settings;
    let mut properties = Vec::new();
    if s.frame_rate.as_f64() > 0.0 {
        properties.push((Key::ExpectedFrameRate, Value::Real(s.frame_rate.as_f64())));
    }
    properties.push((
        Key::MaxKeyFrameInterval,
        Value::Integer(s.key_frame_interval.map_or(0, i64::from)),
    ));
    let seconds = (s.key_frame_interval_duration)
        .filter(|_| s.timescale > 0)
        .map_or(0.0, |ticks| ticks as f64 / f64::from(s.timescale));
    properties.push((Key::MaxKeyFrameIntervalDuration, Value::Real(seconds)));
    properties
}

/// The CoreVideo format of a stream's source frames: video range, as the guest's buffers are
/// (`Epba`).
pub(crate) fn source_format(format: InputFormat) -> FourCc {
    FourCc(u32::from_be_bytes(match format {
        InputFormat::Nv12 => *b"420v",
        InputFormat::P010 => *b"x420",
        InputFormat::P210 => *b"x422",
    }))
}

/// The codec of a profile.
fn codec_of(profile: Profile) -> Codec {
    match profile.codec() {
        EncodeCodec::H264 => Codec::H264,
        EncodeCodec::Hevc => Codec::Hevc,
    }
}

/// One output of the callback, as it came.
struct Raw {
    tag: u64,
    status: ffi::OSStatus,
    dropped: bool,
    sample: Option<Cf>,
}

/// What the output callback writes, which the session's refcon points at.
#[derive(Default)]
struct Shared {
    outputs: Mutex<VecDeque<Raw>>,
    bell: Bell,
    /// What else hears of an output ([`Encoder::rings`]).
    ready: OnceLock<Ready>,
}

/// VideoToolbox's output callback: the frame's sample buffer, retained, or its status, into the
/// [`Shared`] the session's refcon points at, then a ring of its bell and of what hears of it.
///
/// # Safety
/// `refcon` is a strong hold of the session's `Shared`, which the encoder's end lets go of only
/// once the output of every frame the session took is in it; `sample` is null or a live sample
/// buffer.
unsafe extern "C" fn output(
    refcon: *mut c_void,
    source_frame: *mut c_void,
    status: ffi::OSStatus,
    info: u32,
    sample: ffi::CMSampleBufferRef,
) {
    let shared = refcon.cast_const().cast::<Shared>();
    // SAFETY: the session's hold of its `Shared`, made by `Arc::into_raw`, is there until this
    // frame's output is in it. The hold taken here keeps it for the rings past that, which the
    // encoder's end may overtake.
    let shared = unsafe {
        Arc::increment_strong_count(shared);
        Arc::from_raw(shared)
    };
    let raw = Raw {
        tag: source_frame.addr() as u64,
        status,
        dropped: info & ffi::kVTEncodeInfo_FrameDropped != 0,
        // SAFETY: a live sample buffer VideoToolbox hands the callback, or null.
        sample: (status == 0)
            .then(|| unsafe { Cf::retained(sample) })
            .flatten(),
    };
    shared.outputs.lock().push_back(raw);
    shared.bell.ring();
    if let Some(ready) = shared.ready.get() {
        ready.ring();
    }
}

/// A sample VideoToolbox gave (module doc).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sample {
    /// Its NAL units, each behind a four-byte big-endian length.
    pub data: Vec<u8>,
    /// Its presentation time, in the stream's ticks.
    pub pts: i64,
    /// Its decode time, in the stream's ticks, where VideoToolbox gave one.
    pub dts: Option<i64>,
    /// Whether decoding can start at it: no `NotSync` attachment.
    pub sync: bool,
    /// Whether it predicts from other frames: `DependsOnOthers`, else not where it is sync.
    pub depends_on_others: bool,
    /// Whether other frames may predict from it: `IsDependedOnByOthers`, else true.
    pub is_depended_on: bool,
    /// The configuration record of its format description, where it is the first sample or its
    /// record differs from the last one given.
    pub configuration: Option<Arc<[u8]>>,
}

/// What came out for one frame the session took: its sample, none for a frame VideoToolbox
/// dropped, or why it has none.
#[derive(Debug)]
pub struct Output {
    /// The tag the frame was given.
    pub tag: u64,
    /// Its sample, `None` for a dropped frame, or its error.
    pub result: Result<Option<Sample>, VtError>,
}

/// What one call to [`Encoder::encode`] gives: the outputs that came, in decode order, and, where
/// a wait of its ended before the output it waited for, how many frames are still out.
#[derive(Debug)]
pub struct Encoded {
    /// The outputs, in the order VideoToolbox gave them.
    pub outputs: Vec<Output>,
    /// The frames still out where the call's wait ended first ([`OUTPUT_WAIT`]); else 0, however
    /// many are under way.
    pub late: usize,
}

/// A pixel buffer of a session's pool, held until this goes, which a source frame is written into
/// before [`Encoder::encode`] takes it.
pub struct FrameBuffer(Cf);

impl FrameBuffer {
    /// Its CoreVideo pixel format.
    pub fn pixel_format(&self) -> FourCc {
        // SAFETY: a live pixel buffer.
        FourCc(unsafe { ffi::CVPixelBufferGetPixelFormatType(self.0.as_ptr()) })
    }

    /// Its width and height.
    pub fn size(&self) -> (usize, usize) {
        // SAFETY: a live pixel buffer.
        unsafe {
            (
                ffi::CVPixelBufferGetWidth(self.0.as_ptr()),
                ffi::CVPixelBufferGetHeight(self.0.as_ptr()),
            )
        }
    }

    /// The IOSurface its bytes lie in; `None` for a pixel buffer with none.
    pub fn surface(&self) -> Option<Surface> {
        // SAFETY: a live pixel buffer, whose surface (got, not copied) is retained for the
        // `Surface` to hold.
        unsafe { Cf::retained(ffi::CVPixelBufferGetIOSurface(self.0.as_ptr())) }.map(Surface)
    }
}

/// A compression session of one stream on the hardware encoder (module doc).
pub struct Encoder {
    session: Cf,
    /// The output callback's state, of which the session's refcon is another hold.
    shared: Arc<Shared>,
    runtime: Arc<dyn Runtime>,
    /// The ticks a second of the stream's times.
    timescale: i32,
    /// The extension atom its configuration record lies in: `avcC` or `hvcC`.
    record_key: Cf,
    /// The configuration record the samples last carried.
    record: Option<Arc<[u8]>>,
    /// Frames VideoToolbox took whose output has not been taken.
    pending: usize,
    /// The most frames out as [`Encoder::encode`] returns: the guest's `MaxFrameDelayCount`.
    delay: Option<u32>,
    /// How long [`Encoder::encode`] waits for an output: [`OUTPUT_WAIT`], which the measurement
    /// test shortens.
    output_wait: Duration,
}

impl Encoder {
    /// A session of `config` on the hardware encoder, its waits on `runtime`'s clock; refused
    /// where the host has no hardware encoder of the stream, or takes none of its properties.
    pub fn new(config: &EncoderConfig, runtime: Arc<dyn Runtime>) -> Result<Self, VtError> {
        let s = &config.settings;
        let codec = codec_of(s.profile);
        let signed = |n: u32| i32::try_from(n).unwrap_or(i32::MAX);
        let specification = hardware_required()?;
        let attributes = source_attributes(s.input_format(), s.width, s.height)?;
        let record_key = string(match codec {
            Codec::H264 => "avcC",
            Codec::Hevc => "hvcC",
        })?;
        let shared = Arc::<Shared>::default();
        let refcon = Arc::into_raw(Arc::clone(&shared));
        let mut session: ffi::VTCompressionSessionRef = ptr::null();
        // SAFETY: the specification and attributes are live objects the call retains; the refcon
        // is a hold of `shared` of the session's own, which the encoder's end lets go of;
        // `session` takes the created session's retain.
        let status = unsafe {
            ffi::VTCompressionSessionCreate(
                ptr::null(),
                signed(s.width),
                signed(s.height),
                codec.codec_type(),
                specification.as_ptr(),
                attributes.as_ptr(),
                ptr::null(),
                Some(output),
                refcon.cast_mut().cast(),
                &raw mut session,
            )
        };
        let made = checked("VTCompressionSessionCreate", status).and_then(|()| {
            Cf::created(session).ok_or(VtError::new("VTCompressionSessionCreate", -1))
        });
        let session = match made {
            Ok(session) => session,
            Err(error) => {
                // SAFETY: the hold made above, which no session took.
                unsafe { Arc::decrement_strong_count(refcon) };
                return Err(error);
            }
        };
        let mut encoder = Self {
            session,
            shared,
            runtime,
            timescale: i32::try_from(s.timescale).unwrap_or(i32::MAX).max(1),
            record_key,
            record: None,
            pending: 0,
            delay: s.max_frame_delay,
            output_wait: OUTPUT_WAIT,
        };
        let (delay, properties): (Vec<_>, Vec<_>) = (properties_of(config).into_iter())
            .partition(|(key, _)| *key == Key::MaxFrameDelayCount);
        encoder.set_all(&properties)?;
        // The session's own choice, not the guest's: one that refuses it goes on without it.
        match encoder.set_all(&delay) {
            Err(e) if e.status == PROPERTY_NOT_SUPPORTED => {}
            other => other?,
        }
        // SAFETY: a live session.
        let status =
            unsafe { ffi::VTCompressionSessionPrepareToEncodeFrames(encoder.session.as_ptr()) };
        checked("VTCompressionSessionPrepareToEncodeFrames", status)?;
        Ok(encoder)
    }

    /// Whether the session lists `key` among the properties it takes
    /// (`VTSessionCopySupportedPropertyDictionary`); not where it answers none. The measurement
    /// test's: a listed property may still refuse a value.
    #[cfg(test)]
    pub(crate) fn takes(&self, key: Key) -> bool {
        let mut supported: ffi::CFDictionaryRef = ptr::null();
        // SAFETY: a live session; `supported` takes the copied dictionary's retain.
        let status = unsafe {
            ffi::VTSessionCopySupportedPropertyDictionary(self.session.as_ptr(), &raw mut supported)
        };
        let Some(supported) = Cf::created(supported) else {
            return false;
        };
        // SAFETY: a live dictionary, its value got, not copied, and only compared with null; the
        // key is a constant that lives for the process.
        status == 0
            && unsafe { !ffi::CFDictionaryGetValue(supported.as_ptr(), key.constant()).is_null() }
    }

    /// Sets each of `properties` on the session, in order; the first it refuses ends it.
    pub(crate) fn set_all(&mut self, properties: &[(Key, Value)]) -> Result<(), VtError> {
        for (key, value) in properties {
            let object = value.object()?;
            // SAFETY: a live session, key and value, which the call retains or copies.
            let status = unsafe {
                ffi::VTSessionSetProperty(self.session.as_ptr(), key.constant(), object.as_ptr())
            };
            checked(key.call(), status)?;
        }
        Ok(())
    }

    /// Gives the running session `config`'s rate and timing ([`rate_properties`],
    /// [`timing_properties`]), and its `MaxFrameDelayCount`, from the next frame.
    pub fn retune(&mut self, config: &EncoderConfig) -> Result<(), VtError> {
        let mut properties = rate_properties(config);
        properties.extend(timing_properties(config));
        self.set_all(&properties)?;
        self.delay = config.settings.max_frame_delay;
        Ok(())
    }

    /// Has `ready` rung as each output comes, for [`Encoder::come_out`] to be called; told once.
    pub fn rings(&self, ready: Ready) {
        // Told again, it goes on ringing the first.
        let _ = self.shared.ready.set(ready);
    }

    /// The outputs that came since the last call, in VideoToolbox's order, waiting for none.
    pub fn come_out(&mut self) -> Vec<Output> {
        self.drain()
    }

    /// Waits until at most `most` of the frames VideoToolbox took are out, up to `within`:
    /// whether it is so.
    fn out_at_most(&self, most: usize, within: Duration) -> bool {
        let deadline = self.runtime.deadline_in(within);
        let few = || {
            self.pending
                .saturating_sub(self.shared.outputs.lock().len())
                <= most
        };
        (self.shared.bell)
            .wait_until(&*self.runtime, deadline, || few().then_some(()))
            .is_some()
    }

    /// A pixel buffer of the session's pool, for a source frame to be written into.
    pub fn frame_buffer(&self) -> Result<FrameBuffer, VtError> {
        // SAFETY: a live session; its pool is got, not copied, and used while the session lives.
        let pool = unsafe { ffi::VTCompressionSessionGetPixelBufferPool(self.session.as_ptr()) };
        if pool.is_null() {
            return Err(VtError::new("VTCompressionSessionGetPixelBufferPool", -1));
        }
        let mut buffer: ffi::CVPixelBufferRef = ptr::null();
        // SAFETY: a live pool; `buffer` takes the created buffer's retain.
        let status =
            unsafe { ffi::CVPixelBufferPoolCreatePixelBuffer(ptr::null(), pool, &raw mut buffer) };
        checked("CVPixelBufferPoolCreatePixelBuffer", status)?;
        Cf::created(buffer)
            .map(FrameBuffer)
            .ok_or(VtError::new("CVPixelBufferPoolCreatePixelBuffer", -1))
    }

    /// Encodes `frame`, its source written in, as the frame tagged `tag` at `pts` for `duration`
    /// ticks (0 for unknown), a key frame where `force_key_frame`, and returns what came out. It
    /// gives VideoToolbox the frame once fewer than [`UNDER_WAY`] are out, and returns once no
    /// more are than the guest's `MaxFrameDelayCount`, each wait up to [`OUTPUT_WAIT`].
    pub fn encode(
        &mut self,
        frame: &FrameBuffer,
        pts: i64,
        duration: i64,
        force_key_frame: bool,
        tag: u64,
    ) -> Result<Encoded, VtError> {
        let properties = match force_key_frame {
            false => None,
            true => {
                // SAFETY: reads of VideoToolbox's and CoreFoundation's constants, which live
                // for the process.
                let (key, yes) = unsafe {
                    (
                        ffi::kVTEncodeFrameOptionKey_ForceKeyFrame,
                        ffi::kCFBooleanTrue,
                    )
                };
                Some(dictionary(&[(key, yes)])?)
            }
        };
        let time = |value: i64| ffi::CMTime {
            value,
            timescale: self.timescale,
            flags: ffi::kCMTimeFlags_Valid,
            epoch: 0,
        };
        let duration = match duration {
            d if d > 0 => time(d),
            _ => ffi::CMTime::default(),
        };
        let tag_pointer =
            ptr::without_provenance_mut::<c_void>(usize::try_from(tag).unwrap_or(usize::MAX));
        let room = self.out_at_most(UNDER_WAY - 1, self.output_wait);
        let mut info = 0u32;
        // SAFETY: a live session and pixel buffer, which the session retains while it encodes;
        // the properties are live or null; `info` is written.
        let status = unsafe {
            ffi::VTCompressionSessionEncodeFrame(
                self.session.as_ptr(),
                frame.0.as_ptr(),
                time(pts),
                duration,
                properties.as_ref().map_or(ptr::null(), Cf::as_ptr),
                tag_pointer,
                &raw mut info,
            )
        };
        checked("VTCompressionSessionEncodeFrame", status)?;
        self.pending += 1;
        let delay = (self.delay).map_or(UNDER_WAY, |n| usize::try_from(n).unwrap_or(UNDER_WAY));
        let in_time = room && self.out_at_most(delay, self.output_wait);
        let outputs = self.drain();
        Ok(Encoded {
            outputs,
            late: if in_time { 0 } else { self.pending },
        })
    }

    /// Completes the frames up to `pts` (`VTCompressionSessionCompleteFrames`), which returns once
    /// they have come out, and returns what came out: the measurement test's other way of having
    /// each frame's output before the next frame.
    #[cfg(test)]
    pub(crate) fn complete_until(&mut self, pts: i64) -> Result<Vec<Output>, VtError> {
        let until = ffi::CMTime {
            value: pts,
            timescale: self.timescale,
            flags: ffi::kCMTimeFlags_Valid,
            epoch: 0,
        };
        // SAFETY: a live session.
        let status =
            unsafe { ffi::VTCompressionSessionCompleteFrames(self.session.as_ptr(), until) };
        checked("VTCompressionSessionCompleteFrames", status)?;
        Ok(self.drain())
    }

    /// Encodes every frame the session holds, and returns what came out for each frame still out.
    pub fn flush(&mut self) -> Result<Vec<Output>, VtError> {
        // SAFETY: a live session; an invalid time completes every frame. It returns once each
        // has come out.
        let status = unsafe {
            ffi::VTCompressionSessionCompleteFrames(self.session.as_ptr(), ffi::CMTime::default())
        };
        checked("VTCompressionSessionCompleteFrames", status)?;
        Ok(self.drain())
    }

    /// The outputs that came, each made a sample, the pending count lowered by them.
    fn drain(&mut self) -> Vec<Output> {
        let raws: Vec<Raw> = self.shared.outputs.lock().drain(..).collect();
        self.pending = self.pending.saturating_sub(raws.len());
        (raws.into_iter())
            .map(|raw| Output {
                tag: raw.tag,
                result: match (raw.status, raw.sample) {
                    (0, None) => Ok(None),
                    (0, Some(_)) if raw.dropped => Ok(None),
                    (0, Some(sample)) => self.sample_of(&sample).map(Some),
                    (status, _) => Err(VtError::new("the encoded frame", status)),
                },
            })
            .collect()
    }

    /// The [`Sample`] of `buffer`, a sample buffer VideoToolbox gave.
    fn sample_of(&mut self, buffer: &Cf) -> Result<Sample, VtError> {
        let sb = buffer.as_ptr();
        // SAFETY: a live sample buffer; its block is got, not copied, and read while it lives.
        let block = unsafe { ffi::CMSampleBufferGetDataBuffer(sb) };
        if block.is_null() {
            return Err(VtError::new("CMSampleBufferGetDataBuffer", -1));
        }
        // SAFETY: a live block buffer.
        let length = unsafe { ffi::CMBlockBufferGetDataLength(block) };
        let mut data = vec![0u8; length];
        // SAFETY: `data` holds the block's `length` bytes, which the call copies.
        let status =
            unsafe { ffi::CMBlockBufferCopyDataBytes(block, 0, length, data.as_mut_ptr().cast()) };
        checked("CMBlockBufferCopyDataBytes", status)?;
        // SAFETY: a live sample buffer.
        let (pts, dts) = unsafe {
            (
                ffi::CMSampleBufferGetPresentationTimeStamp(sb),
                ffi::CMSampleBufferGetDecodeTimeStamp(sb),
            )
        };
        let pts = self
            .ticks(pts)
            .ok_or(VtError::new("CMSampleBufferGetPresentationTimeStamp", -1))?;
        let dts = self.ticks(dts);
        // SAFETY: a live sample buffer; its attachments array and its first dictionary are got,
        // not copied, and read while it lives; the keys are constants that live for the process.
        let (not_sync, depends, depended) = unsafe {
            let attachments = ffi::CMSampleBufferGetSampleAttachmentsArray(sb, 0);
            let first = match attachments.is_null() || ffi::CFArrayGetCount(attachments) < 1 {
                true => ptr::null(),
                false => ffi::CFArrayGetValueAtIndex(attachments, 0),
            };
            (
                flag_in(first, ffi::kCMSampleAttachmentKey_NotSync),
                flag_in(first, ffi::kCMSampleAttachmentKey_DependsOnOthers),
                flag_in(first, ffi::kCMSampleAttachmentKey_IsDependedOnByOthers),
            )
        };
        let sync = !not_sync.unwrap_or(false);
        let record = self.record_of(sb);
        let same = matches!((&record, &self.record), (Some(r), Some(last)) if **last == r[..]);
        let configuration = match record {
            Some(record) if !same => {
                let record: Arc<[u8]> = record.into();
                self.record = Some(Arc::clone(&record));
                Some(record)
            }
            _ => None,
        };
        Ok(Sample {
            data,
            pts,
            dts,
            sync,
            depends_on_others: depends.unwrap_or(!sync),
            is_depended_on: depended.unwrap_or(true),
            configuration,
        })
    }

    /// The configuration record of the format description of `sb`, a live sample buffer.
    fn record_of(&self, sb: ffi::CMSampleBufferRef) -> Option<Vec<u8>> {
        // SAFETY: a live sample buffer; its format description, its extension and the atom are
        // got, not copied, and read while it lives.
        unsafe {
            let format = ffi::CMSampleBufferGetFormatDescription(sb);
            if format.is_null() {
                return None;
            }
            let atoms = ffi::CMFormatDescriptionGetExtension(
                format,
                ffi::kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms,
            );
            if !super::is_type(atoms, ffi::CFDictionaryGetTypeID) {
                return None;
            }
            bytes_of(ffi::CFDictionaryGetValue(atoms, self.record_key.as_ptr()))
        }
    }

    /// `time` in the stream's ticks, where it is valid.
    fn ticks(&self, time: ffi::CMTime) -> Option<i64> {
        if time.flags & ffi::kCMTimeFlags_Valid == 0 || time.timescale <= 0 {
            return None;
        }
        if time.timescale == self.timescale {
            return Some(time.value);
        }
        let ticks =
            i128::from(time.value) * i128::from(self.timescale) / i128::from(time.timescale);
        i64::try_from(ticks).ok()
    }
}

impl Drop for Encoder {
    fn drop(&mut self) {
        // The frames still out come out first, so that no callback finds the session gone.
        let all_out = self.out_at_most(0, OUTPUT_WAIT);
        // SAFETY: a live session, invalidated once.
        unsafe { ffi::VTCompressionSessionInvalidate(self.session.as_ptr()) };
        if all_out {
            // SAFETY: the session's hold, made by `Arc::into_raw`, let go of once: every frame's
            // output is in `shared`, so no callback has yet to take a hold of its own. Where one
            // never came, the hold stays, for a callback that comes after all.
            unsafe { Arc::decrement_strong_count(Arc::as_ptr(&self.shared)) };
        }
    }
}

/// The encoder specification that requires the hardware encoder.
fn hardware_required() -> Result<Cf, VtError> {
    // SAFETY: reads of the frameworks' constant key and value, which live for the process.
    let (key, yes) = unsafe {
        (
            ffi::kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder,
            ffi::kCFBooleanTrue,
        )
    };
    dictionary(&[(key, yes)])
}

/// The source image buffer attributes of frames of `format` at `width` by `height`, which the
/// session's pool makes its buffers by: IOSurfaces of that format and size.
fn source_attributes(format: InputFormat, width: u32, height: u32) -> Result<Cf, VtError> {
    let signed = |n: u32| i32::try_from(n).unwrap_or(i32::MAX);
    let pixel_format = number(i32::from_ne_bytes(source_format(format).0.to_ne_bytes()))?;
    let width = number(signed(width))?;
    let height = number(signed(height))?;
    let surface = dictionary(&[])?;
    // SAFETY: reads of CoreVideo's constant keys, which live for the process.
    let keys = unsafe {
        [
            ffi::kCVPixelBufferPixelFormatTypeKey,
            ffi::kCVPixelBufferWidthKey,
            ffi::kCVPixelBufferHeightKey,
            ffi::kCVPixelBufferIOSurfacePropertiesKey,
        ]
    };
    let values = [&pixel_format, &width, &height, &surface].map(Cf::as_ptr);
    let pairs: Vec<_> = keys.into_iter().zip(values).collect();
    dictionary(&pairs)
}

/// A profile the host's hardware encodes, and the largest picture it takes of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncoderOffer {
    /// The profile.
    pub profile: Profile,
    /// The widest picture.
    pub max_width: u32,
    /// The tallest picture.
    pub max_height: u32,
}

/// `kVTPropertyNotSupportedErr`: a property, or its value, the session does not take.
const PROPERTY_NOT_SUPPORTED: i32 = -12900;

/// The size the encoder's properties are asked at: one every hardware encoder takes.
const ASK_SIZE: (i32, i32) = (1920, 1080);

/// The `ProfileLevel` values the hardware encoder of `codec` lists at `ASK_SIZE`
/// (`VTCopySupportedPropertyDictionaryForEncoder`); `None` where the host has no hardware
/// encoder of it.
pub(crate) fn hardware_profile_levels(codec: Codec) -> Option<Vec<String>> {
    let specification = hardware_required().ok()?;
    let mut id: ffi::CFStringRef = ptr::null();
    let mut supported: ffi::CFDictionaryRef = ptr::null();
    // SAFETY: a live specification; `id` and `supported` take the created objects' retains.
    let status = unsafe {
        ffi::VTCopySupportedPropertyDictionaryForEncoder(
            ASK_SIZE.0,
            ASK_SIZE.1,
            codec.codec_type(),
            specification.as_ptr(),
            &raw mut id,
            &raw mut supported,
        )
    };
    let _id = Cf::created(id);
    let supported = Cf::created(supported);
    if status != 0 {
        return None;
    }
    let supported = supported?;
    // SAFETY: a live dictionary, its values got, not copied, and read while it lives; the keys
    // are constants that live for the process.
    unsafe {
        let description = ffi::CFDictionaryGetValue(
            supported.as_ptr(),
            ffi::kVTCompressionPropertyKey_ProfileLevel,
        );
        if !super::is_type(description, ffi::CFDictionaryGetTypeID) {
            return Some(Vec::new());
        }
        let list = ffi::CFDictionaryGetValue(description, ffi::kVTPropertySupportedValueListKey);
        if !super::is_type(list, ffi::CFArrayGetTypeID) {
            return Some(Vec::new());
        }
        let count = ffi::CFArrayGetCount(list).max(0);
        Some(
            (0..count)
                .filter_map(|i| text_of(ffi::CFArrayGetValueAtIndex(list, i)))
                .collect(),
        )
    }
}

/// The sizes a session is tried at for a profile's largest picture, widest first: the first that
/// VideoToolbox makes a hardware session of is the profile's.
const SIZES: [(u32, u32); 6] = [
    (16384, 16384),
    (8192, 8192),
    (8192, 4320),
    (4096, 4096),
    (4096, 2304),
    (1920, 1080),
];

/// Each profile the host's hardware encodes, of those the paravirtual encoders write: those whose
/// `AutoLevel` its hardware encoder's `ProfileLevel` lists ([`hardware_profile_levels`]), each
/// with the largest of [`SIZES`] at which a session of it is made, none where none is.
pub fn encoder_offers(runtime: &Arc<dyn Runtime>) -> Vec<EncoderOffer> {
    let mut offers = Vec::new();
    for codec in [Codec::H264, Codec::Hevc] {
        let Some(names) = hardware_profile_levels(codec) else {
            continue;
        };
        for profile in names.iter().filter_map(|name| auto_level_profile(name)) {
            let made = SIZES.into_iter().find(|&(width, height)| {
                let mut config = EncoderConfig {
                    settings: crate::codec::encode::EncoderSettings::new(profile, width, height),
                    quality: None,
                };
                config.settings.timescale = crate::paravirt::encoder::TICKS_PER_SECOND;
                Encoder::new(&config, Arc::clone(runtime)).is_ok()
            });
            if let Some((max_width, max_height)) = made {
                offers.push(EncoderOffer {
                    profile,
                    max_width,
                    max_height,
                });
            }
        }
    }
    offers
}

#[cfg(test)]
mod tests;
