//! The encoder above the accelerator: it checks the settings against the
//! driver, picks the coded size, level and number of B pictures, writes
//! the parameter sets and configuration record, plans each frame
//! ([`super::gop`]), numbers it, writes its slice header, and turns what
//! the accelerator encodes into [`EncodedSample`]s in decode order. The
//! accelerator ([`Accelerator`]) uploads frames and runs the hardware;
//! VA-API's is the VA-API backend's.
//!
//! Frames come in display order, or, where the settings say so
//! ([`EncoderSettings::coding_order`]), in the order an encoder above this
//! one codes them, each at its own place in display order, which
//! [`super::gop`]'s `CodingOrder` plans as they come.
//!
//! In display order without B pictures, the caller may choose which P
//! pictures are references ([`Encoder::set_disposable`]): one that is not
//! predicts from the last reference and leaves it the last, so that a
//! receiver can leave it out.
//!
//! A stream without B pictures or a hard limit holds its last picture back
//! from the accelerator's stream ([`Accelerator::keep`]) until the next
//! frame or a flush, so that the caller can have it coded again in its
//! place ([`Encoder::encode_in_place`]): from the references it was coded
//! from, with the same order count and decode time, at the QP the settings
//! give then.

use std::collections::VecDeque;
use std::sync::Arc;

use super::gop::{
    CODING_ORDER_REFERENCES, CodingOrder, DecodeTimes, GopConfig, GopPlanner, Planned,
};
use super::limit_rate::LimitRate;
use super::record::Record;
use super::{
    Codec, Coded, EncodedSample, EncoderSettings, FailedSample, FrameRate, FrameType, InputFrame,
    Profile, RateControl, Unsupported, h264, hevc, nal,
};
use crate::codec::num::ToUsize;

/// The QP of the PPS, which slices of a bitrate-controlled stream start
/// from.
const PPS_QP: u8 = 26;
/// `MaxNumMergeCand` the HEVC slice headers say.
const MAX_NUM_MERGE_CAND: u8 = 5;
/// Ours: how many times a picture held to a hard limit is coded at most,
/// each try after the first at a higher QP ([`LimitRate::retry`]), before
/// it is kept at whatever it took.
const LIMIT_TRIES: u32 = 4;

/// What the driver allows, as the encoder needs it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DriverLimits {
    /// Whether the driver takes a constant QP (`VA_RC_CQP`).
    pub constant_qp: bool,
    /// Whether it takes a constant bitrate (`VA_RC_CBR`).
    pub constant_bit_rate: bool,
    /// Whether it takes a variable bitrate (`VA_RC_VBR`).
    pub variable_bit_rate: bool,
    /// Whether it takes a quality-defined variable bitrate (`VA_RC_QVBR`).
    pub quality_variable_bit_rate: bool,
    /// References each list takes.
    pub max_l0: u32,
    /// References list 1 takes: 0 where the driver has no B pictures.
    pub max_l1: u32,
    /// Whether it takes no HEVC slice with references in one list alone: a
    /// P picture's is then a B slice with its one reference in both.
    pub both_lists: bool,
    /// The surface sizes the encoder takes.
    pub min_width: u32,
    /// The shortest surface it encodes.
    pub min_height: u32,
    /// The widest surface it encodes.
    pub max_width: u32,
    /// The tallest surface it encodes.
    pub max_height: u32,
    /// What the coded width is a multiple of beside the codec's own
    /// block, a power of two: 1 where the driver states nothing.
    pub width_alignment: u32,
    /// What the coded height is a multiple of beside the codec's own
    /// block, a power of two: 1 where the driver states nothing.
    pub height_alignment: u32,
    /// HEVC's tools, resolved from what the driver allows and requires.
    pub hevc_tools: Option<hevc::Tools>,
}

/// The parameter sets of a stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Headers {
    /// H.264's.
    H264 {
        /// The sequence parameter set.
        sps: h264::Sps,
        /// The picture parameter set.
        pps: h264::Pps,
    },
    /// HEVC's: the VPS is made from the SPS.
    Hevc {
        /// The video and sequence parameter sets.
        sps: hevc::Sps,
        /// The picture parameter set.
        pps: hevc::Pps,
    },
}

/// What a packed header is to the driver (va.h, `VAEncPackedHeaderType`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackedKind {
    /// The sequence's parameter sets (`VAEncPackedHeaderSequence`).
    Sequence,
    /// A picture's parameter set (`VAEncPackedHeaderPicture`).
    Picture,
    /// A slice header (`VAEncPackedHeaderSlice`).
    Slice,
}

/// A packed header: NAL units in Annex B form, escaped, and their length
/// in bits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedUnit {
    /// What the driver is to take it as.
    pub kind: PackedKind,
    /// The bytes: a start code, then the escaped NAL unit.
    pub data: Vec<u8>,
    /// Its length in bits, the start code and any emulation prevention bytes included.
    pub bits: usize,
}

impl PackedUnit {
    /// A whole NAL unit behind a start code.
    fn whole(kind: PackedKind, unit: &[u8]) -> Result<Self, Unsupported> {
        let data = [&nal::START_CODE, unit].concat();
        let bits = (data.len().checked_mul(8))
            .ok_or_else(|| Unsupported::overflow("a packed unit's length"))?;
        Ok(Self { kind, data, bits })
    }

    /// A slice header of `bits` bits in `raw` (`header` bytes of NAL unit
    /// header, then the rest), escaped behind a start code; the length
    /// counts the start code and the emulation prevention bytes added.
    fn slice(raw: &[u8], header: usize, bits: usize) -> Result<Self, Unsupported> {
        let (header, rbsp) = raw.split_at_checked(header).unwrap_or((raw, &[]));
        let data = [&nal::START_CODE, &nal::escape(header, rbsp)[..]].concat();
        // The start code's and the emulation prevention bytes' bits on top
        // of the header's.
        let bits = (data.len().checked_sub(raw.len()))
            .and_then(|added| added.checked_mul(8))
            .and_then(|added| added.checked_add(bits))
            .ok_or_else(|| Unsupported::overflow("a packed slice header's length"))?;
        Ok(Self {
            kind: PackedKind::Slice,
            data,
            bits,
        })
    }
}

/// What the accelerator is configured with, once.
#[derive(Debug)]
pub struct StreamParams<'a> {
    /// The guest's settings for the stream.
    pub settings: &'a EncoderSettings,
    /// The size encoded, before the SPS crops it to the settings' size.
    pub coded_width: u32,
    /// The coded height, a whole number of macroblocks or coding blocks.
    pub coded_height: u32,
    /// Consecutive B pictures the stream has, 0 for none.
    pub b_frames: u32,
    /// References the DPB holds.
    pub max_references: u32,
    /// Frames from one IDR picture to the next, 0 for no limit.
    pub intra_period: u32,
    /// Whether the encoder picks each picture's QP, which its slice header
    /// says ([`super::limit_rate`]): the driver is then configured for a
    /// constant QP, and given no rate control or HRD, whatever the
    /// settings' rate control.
    pub picture_qp: bool,
}

/// A reference picture, as the pictures that predict from it name it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReferencePicture {
    /// Its number among the references ([`Planned::reference`]).
    pub number: u64,
    /// Its order count: H.264's `TopFieldOrderCnt`, or HEVC's POC.
    pub poc: i32,
    /// H.264's `frame_num`.
    pub frame_num: u32,
}

/// One picture for the accelerator to encode.
#[derive(Debug)]
pub struct PictureParams<'a> {
    /// The guest's settings, as they are for this picture.
    pub settings: &'a EncoderSettings,
    /// The stream's parameter sets.
    pub headers: &'a Headers,
    /// Whether it is an IDR, P or B picture.
    pub frame_type: FrameType,
    /// Its order count.
    pub poc: i32,
    /// H.264's `frame_num`.
    pub frame_num: u32,
    /// Its number if it is a reference.
    pub reference: Option<u64>,
    /// The reference list 0 predicts from, for a P or B picture.
    pub list0: Option<ReferencePicture>,
    /// The reference list 1 predicts from, for a B picture, or a P picture
    /// that takes its own in both ([`DriverLimits::both_lists`]).
    pub list1: Option<ReferencePicture>,
    /// The references held before it, oldest first.
    pub dpb: &'a [ReferencePicture],
    /// The references held after it, by number.
    pub retained: &'a [u64],
    /// The parameter sets to send before the slice: on IDR pictures.
    pub parameter_sets: &'a [PackedUnit],
    /// The slice header, packed.
    pub slice_header: &'a PackedUnit,
    /// The H.264 slice header, for an H.264 stream.
    pub h264_slice: Option<&'a h264::SliceHeader>,
    /// The HEVC slice header, for an HEVC stream.
    pub hevc_slice: Option<&'a hevc::SliceHeader>,
    /// Whether rate control, frame rate and HRD are to be sent: on the
    /// first picture, and after they change.
    pub rate_control_changed: bool,
}

/// Uploads frames and encodes pictures on the hardware.
pub trait Accelerator {
    /// An uploaded frame, such as a VA surface.
    type Input;
    /// The accelerator's error, which carries the encoder's too.
    type Error: From<Unsupported>;

    /// Prepares for the stream, before the first frame, and again after
    /// [`Accelerator::renew`] says so.
    fn configure(&mut self, stream: &StreamParams<'_>) -> Result<(), Self::Error>;

    /// Whether it stopped at a picture whose work ran past its deadline and
    /// the hardware was since found done with that work: it is then
    /// configured again before the next frame, which starts the stream
    /// again. Until it is configured it answers the same.
    fn renew(&mut self) -> bool {
        false
    }

    /// Copies a frame out of host memory.
    fn upload(&mut self, frame: &InputFrame<'_>) -> Result<Self::Input, Self::Error>;

    /// Encodes one picture and returns what the hardware wrote: an Annex B
    /// byte stream of its NAL units, parameter sets included. The picture
    /// is not the stream's until [`Accelerator::keep`]: before it, the
    /// same picture may be encoded again in its place, at another QP.
    fn encode(
        &mut self,
        input: &Self::Input,
        picture: &PictureParams<'_>,
    ) -> Result<Vec<u8>, Self::Error>;

    /// Takes the picture last encoded as the stream's: it becomes a
    /// reference if it is one, and the references it does not retain are
    /// let go.
    fn keep(&mut self, picture: &PictureParams<'_>);
}

/// A frame waiting to be encoded.
#[derive(Debug)]
struct Pending<I> {
    input: I,
    pts: i64,
    duration: i64,
    id: u64,
}

/// What a picture's slice header is made from.
#[derive(Clone, Copy)]
struct SliceAt {
    frame_type: FrameType,
    /// Whether it is a reference.
    reference: bool,
    order: i32,
    frame_num: u32,
    idr_pic_id: u32,
    list0: Option<ReferencePicture>,
    list1: Option<ReferencePicture>,
    qp: u8,
}

/// An H.264 or HEVC encoder over an [`Accelerator`].
pub struct Encoder<A: Accelerator> {
    accelerator: A,
    settings: EncoderSettings,
    headers: Headers,
    parameter_sets: Vec<PackedUnit>,
    coded_size: (u32, u32),
    b_frames: u32,
    max_references: usize,
    both_lists: bool,
    /// The configuration record, as the hardware's parameter sets make it.
    record: Record,
    planner: GopPlanner<Pending<A::Input>>,
    /// The planner of frames that come in coding order
    /// ([`EncoderSettings::coding_order`]), which then plans every frame.
    coding: Option<CodingOrder>,
    times: DecodeTimes,
    /// In coding order, the next sample's DTS: one duration after the
    /// last's, the first one duration before its PTS ([`Self::coded_dts`]).
    next_coded_dts: Option<i64>,
    dpb: VecDeque<ReferencePicture>,
    /// H.264's `frame_num` for the next picture, and the next IDR
    /// picture's `idr_pic_id`.
    frame_num: u32,
    idr_pic_id: u32,
    rate_control_changed: bool,
    last_pts: Option<i64>,
    /// A picture failed: the next frame is coded as an IDR picture, since
    /// the references the stream would predict from are gone.
    restart: bool,
    /// Our rate control, where the stream is held to a hard limit
    /// ([`picks_qp`]).
    limit_rate: Option<LimitRate>,
    /// Pictures kept since the last IDR picture, counting it.
    since_key: u32,
    /// The last picture coded, held back from the accelerator's stream
    /// (module doc).
    held: Option<Held>,
}

/// The last picture coded, not yet the accelerator's (module doc): where
/// it was planned, the encoder's state before it, and the picture as the
/// accelerator last coded it.
struct Held {
    frame_type: FrameType,
    order: u32,
    reference: Option<u64>,
    forward: Option<u64>,
    backward: Option<u64>,
    pts: i64,
    /// Its sample's DTS, which coding it again takes.
    dts: i64,
    before: Before,
    picture: Unkept,
}

/// The encoder's state before a picture: what coding it again starts from.
struct Before {
    dpb: VecDeque<ReferencePicture>,
    frame_num: u32,
    idr_pic_id: u32,
    since_key: u32,
    rate_control_changed: bool,
    record: Record,
}

/// A picture's [`PictureParams`] as the accelerator last coded it, without
/// the encoder's settings, headers and parameter sets, which
/// [`Accelerator::keep`] is given as they are then.
struct Unkept {
    frame_type: FrameType,
    poc: i32,
    frame_num: u32,
    reference: Option<u64>,
    list0: Option<ReferencePicture>,
    list1: Option<ReferencePicture>,
    dpb: Vec<ReferencePicture>,
    retained: Vec<u64>,
    slice_header: PackedUnit,
    h264_slice: Option<h264::SliceHeader>,
    hevc_slice: Option<hevc::SliceHeader>,
    rate_control_changed: bool,
}

/// `value` rounded up to a multiple of `to`, a power of two; none past a
/// u32.
fn align(value: u32, to: u32) -> Option<u32> {
    value.checked_next_multiple_of(to)
}

fn check(condition: bool, why: impl FnOnce() -> String) -> Result<(), Unsupported> {
    if condition {
        Ok(())
    } else {
        Err(Unsupported(why()))
    }
}

/// Checks what settings ask for, the driver aside.
fn check_settings(settings: &EncoderSettings) -> Result<(), Unsupported> {
    let s = settings;
    check(s.width > 0 && s.height > 0, || "an empty picture".into())?;
    check(
        s.width.is_multiple_of(2) && s.height.is_multiple_of(2),
        || {
            format!(
                "{}x{}: the encoder takes even sizes alone",
                s.width, s.height
            )
        },
    )?;
    check(
        s.frame_rate.numerator > 0 && s.frame_rate.denominator > 0,
        || "a frame rate of 0".into(),
    )?;
    check(s.timescale > 0, || "a timescale of 0".into())?;
    match s.rate_control {
        RateControl::ConstantQp {
            intra,
            predicted,
            bidirectional,
        } => check(intra.max(predicted).max(bidirectional) <= 51, || {
            "a QP above 51".into()
        }),
        RateControl::ConstantBitRate { bits_per_second } => {
            check(bits_per_second > 0, || "a bitrate of 0".into())
        }
        RateControl::VariableBitRate {
            average_bits_per_second,
            peak_bits_per_second,
        }
        | RateControl::QualityVariableBitRate {
            average_bits_per_second,
            peak_bits_per_second,
            ..
        } => check(
            average_bits_per_second > 0 && peak_bits_per_second >= average_bits_per_second,
            || "a bitrate of 0, or a peak under the average".into(),
        ),
    }
}

/// The average and the peak a rate control aims at, in bits a second;
/// none for a constant QP.
fn rates(rate_control: RateControl) -> Option<(u32, u32)> {
    match rate_control {
        RateControl::ConstantQp { .. } => None,
        RateControl::ConstantBitRate { bits_per_second } => {
            Some((bits_per_second, bits_per_second))
        }
        RateControl::VariableBitRate {
            average_bits_per_second,
            peak_bits_per_second,
        }
        | RateControl::QualityVariableBitRate {
            average_bits_per_second,
            peak_bits_per_second,
            ..
        } => Some((average_bits_per_second, peak_bits_per_second)),
    }
}

/// Whether ours picks each picture's QP: where the stream is held to a
/// hard limit by a rate and the driver takes a constant QP. No driver is
/// asked whether its own rate control would keep the limit: VA-API has no
/// way to, and radeonsi passes the HRD buffer it is given.
fn picks_qp(settings: &EncoderSettings, limits: &DriverLimits) -> bool {
    settings.hard_limit && limits.constant_qp && rates(settings.rate_control).is_some()
}

/// Our rate control for a stream of `settings` at `coded_size`, where it
/// picks each picture's QP ([`picks_qp`]).
fn limit_rate(
    settings: &EncoderSettings,
    limits: &DriverLimits,
    coded_size: (u32, u32),
) -> Result<Option<LimitRate>, Unsupported> {
    if !picks_qp(settings, limits) {
        return Ok(None);
    }
    let Some((average, peak)) = rates(settings.rate_control) else {
        return Ok(None);
    };
    let pixels = u64::from(coded_size.0)
        .checked_mul(u64::from(coded_size.1))
        .ok_or_else(|| Unsupported::overflow("the coded size's pixels"))?;
    Ok(Some(LimitRate::new(
        pixels,
        settings.frame_rate.as_f64(),
        settings.timescale,
        average,
        hard_limit(settings, peak)?,
    )))
}

/// The bits a stream held to a hard limit may put in any second: its
/// buffer and a second at its peak.
fn hard_limit(settings: &EncoderSettings, peak: u32) -> Result<u64, Unsupported> {
    u64::from(settings.buffer_bits(peak).0)
        .checked_add(u64::from(peak))
        .ok_or_else(|| Unsupported::overflow("the hard limit"))
}

fn rate_control_supported(rate_control: RateControl, limits: &DriverLimits) -> bool {
    match rate_control {
        RateControl::ConstantQp { .. } => limits.constant_qp,
        RateControl::ConstantBitRate { .. } => limits.constant_bit_rate,
        RateControl::VariableBitRate { .. } => limits.variable_bit_rate,
        RateControl::QualityVariableBitRate { .. } => limits.quality_variable_bit_rate,
    }
}

/// `num_units_in_tick` and `time_scale` for a frame rate, `ticks_per_frame`
/// ticks a frame (2 for H.264's VUI, 1 for HEVC's).
pub(super) fn timing(rate: FrameRate, ticks_per_frame: u32) -> Option<(u32, u32)> {
    let rate = rate.reduced();
    Some((
        rate.denominator,
        rate.numerator.checked_mul(ticks_per_frame)?,
    ))
}

impl<A: Accelerator> Encoder<A> {
    /// An encoder for `settings` on `accelerator`, within what the driver
    /// allows.
    pub fn new(
        accelerator: A,
        settings: EncoderSettings,
        limits: &DriverLimits,
    ) -> Result<Self, A::Error> {
        check_settings(&settings)?;
        let s = &settings;
        // Our rate control takes the driver's constant QP alone.
        let ours = picks_qp(s, limits);
        check(
            ours || rate_control_supported(s.rate_control, limits),
            || format!("the driver lacks {:?}", s.rate_control),
        )?;
        check(
            s.width <= limits.max_width && s.height <= limits.max_height,
            || {
                format!(
                    "{}x{} is over the driver's {}x{}",
                    s.width, s.height, limits.max_width, limits.max_height
                )
            },
        )?;
        // Whether a picture may predict from references on both sides.
        let bidirectional = s.profile.has_b_slices() && limits.max_l1 >= 1 && limits.max_l0 >= 1;
        let reorder = s.allow_frame_reordering && bidirectional && !s.coding_order;
        // One B picture between references, which holds one frame back.
        let b_frames = u32::from(reorder && s.max_frame_delay != Some(0));
        // Whether a frame may come out of display order: a B picture of
        // ours, or a frame in coding order sent after a later one.
        let reordered = b_frames > 0 || s.coding_order;
        // The references, and with the picture being coded, the pictures
        // the DPB holds: in coding order, CodingOrder's.
        let (max_references, dpb_pictures): (u32, u32) = if reordered {
            const _: () = assert!(CODING_ORDER_REFERENCES == 2);
            (2, 3)
        } else {
            (1, 2)
        };
        let peak = s.rate_control.peak_bits_per_second();
        let fps = s.frame_rate.as_f64();
        // The coded size: the settings' raised to the driver's least and
        // rounded up to `to`, and what the SPS crops off it.
        // The codec's block, or the driver's alignment where it is wider.
        let coded = |to: u32| {
            let size = |value: u32, least: u32, alignment: u32| {
                let coded = align(value.max(least), to.max(alignment))?;
                Some((coded, coded.checked_sub(value)?))
            };
            size(s.width, limits.min_width, limits.width_alignment)
                .zip(size(s.height, limits.min_height, limits.height_alignment))
                .ok_or_else(|| Unsupported::overflow("the coded size"))
        };
        let (headers, coded_size) = match s.profile.codec() {
            Codec::H264 => {
                let ((coded_width, crop_right), (coded_height, crop_bottom)) = coded(16)?;
                let needs = h264::LevelNeeds {
                    profile: s.profile,
                    width_in_mbs: coded_width / 16,
                    height_in_mbs: coded_height / 16,
                    frames_per_second: fps,
                    bits_per_second: peak,
                    dpb_frames: max_references,
                };
                let sps = h264::Sps {
                    profile: s.profile,
                    level_idc: h264::choose_level(s.level, &needs),
                    max_num_ref_frames: u8::try_from(max_references).unwrap_or(1),
                    width_in_mbs: coded_width / 16,
                    height_in_mbs: coded_height / 16,
                    crop_right,
                    crop_bottom,
                    vui: h264::Vui {
                        sample_aspect_ratio: s.sample_aspect_ratio,
                        full_range: s.full_range,
                        colour: s.colour,
                        timing: timing(s.frame_rate, 2),
                        max_num_reorder_frames: u32::from(reordered),
                        max_dec_frame_buffering: max_references,
                    },
                };
                let pps = h264::Pps {
                    profile: s.profile,
                    entropy: s.h264_entropy(),
                    pic_init_qp: PPS_QP,
                    transform_8x8_mode_flag: s.profile == Profile::H264High,
                };
                (Headers::H264 { sps, pps }, (coded_width, coded_height))
            }
            Codec::Hevc => {
                let tools = limits
                    .hevc_tools
                    .ok_or_else(|| Unsupported("the driver reports no HEVC tools".into()))?;
                let min_cb = 1u32
                    .checked_shl(u32::from(tools.log2_min_cb_size))
                    .ok_or_else(|| Unsupported::overflow("the least coding block"))?;
                let ((coded_width, crop_right), (coded_height, crop_bottom)) = coded(min_cb)?;
                let needs = hevc::LevelNeeds {
                    profile: s.profile,
                    width: coded_width,
                    height: coded_height,
                    frames_per_second: fps,
                    bits_per_second: peak,
                    dpb_pictures,
                };
                let mut tools = tools;
                // cu_qp_delta lets rate control change QP inside a
                // picture; a constant QP has no use for it, nor our rate
                // control, which picks one a picture.
                if ours || matches!(s.rate_control, RateControl::ConstantQp { .. }) {
                    tools.cu_qp_delta = tools.cu_qp_delta && tools.cu_qp_delta_required;
                }
                let sps = hevc::Sps {
                    profile: s.profile,
                    level_idc: hevc::choose_level(s.level, &needs),
                    width: coded_width,
                    height: coded_height,
                    crop_right,
                    crop_bottom,
                    max_dec_pic_buffering_minus1: max_references,
                    max_num_reorder_pics: u32::from(reordered),
                    tools,
                    vui: hevc::Vui {
                        sample_aspect_ratio: s.sample_aspect_ratio,
                        full_range: s.full_range,
                        colour: s.colour,
                        timing: timing(s.frame_rate, 1),
                    },
                };
                let pps = hevc::Pps {
                    init_qp: PPS_QP,
                    tools,
                };
                (Headers::Hevc { sps, pps }, (coded_width, coded_height))
            }
        };
        let limit_rate = limit_rate(s, limits, coded_size)?;
        let (parameter_sets, record_units) = parameter_sets(&headers)?;
        let record = Record::new(settings.profile.codec(), record_units)
            .ok_or_else(|| Unsupported("our own SPS did not read back".into()))?;
        let planner = GopPlanner::new(GopConfig {
            key_frame_interval: settings.key_frame_interval,
            key_frame_interval_duration: settings.key_frame_interval_duration,
            b_frames,
        });
        let coding = settings.coding_order.then(|| {
            CodingOrder::new(
                settings.key_frame_interval,
                settings.key_frame_interval_duration,
                bidirectional,
            )
        });
        let both_lists = limits.both_lists && settings.profile.codec() == Codec::Hevc;
        let mut encoder = Self {
            accelerator,
            settings,
            headers,
            parameter_sets,
            coded_size,
            b_frames,
            max_references: max_references.to_usize(),
            both_lists,
            record,
            planner,
            coding,
            times: DecodeTimes::new(),
            next_coded_dts: None,
            dpb: VecDeque::new(),
            frame_num: 0,
            idr_pic_id: 0,
            rate_control_changed: true,
            last_pts: None,
            restart: false,
            limit_rate,
            since_key: 0,
            held: None,
        };
        encoder.configure()?;
        Ok(encoder)
    }

    /// Configures the accelerator for the stream, with the settings as they
    /// are now.
    fn configure(&mut self) -> Result<(), A::Error> {
        let s = &self.settings;
        self.accelerator.configure(&StreamParams {
            settings: s,
            coded_width: self.coded_size.0,
            coded_height: self.coded_size.1,
            // In coding order, the stream's B pictures run one at a time, and
            // nothing waits here.
            b_frames: if s.coding_order { 1 } else { self.b_frames },
            max_references: u32::try_from(self.max_references).unwrap_or(u32::MAX),
            intra_period: s.key_frame_interval.unwrap_or(0),
            picture_qp: self.limit_rate.is_some(),
        })
    }

    /// Before a frame is taken: configures an accelerator again whose late
    /// work the hardware is done with ([`Accelerator::renew`]), the frame
    /// coded as an IDR picture.
    fn renew(&mut self) -> Result<(), A::Error> {
        if self.accelerator.renew() {
            self.start_again();
            self.configure()?;
        }
        Ok(())
    }

    /// The settings, as changed since.
    pub fn settings(&self) -> &EncoderSettings {
        &self.settings
    }

    /// The configuration record (`avcC` or `hvcC`) of the parameter sets
    /// in use.
    pub fn configuration(&self) -> Arc<[u8]> {
        self.record.current()
    }

    /// The size the hardware encodes, before cropping.
    pub fn coded_size(&self) -> (u32, u32) {
        self.coded_size
    }

    /// B pictures in a run of ours, which hold frames back; 0 when each
    /// frame's sample comes out as it goes in.
    pub fn b_frames(&self) -> u32 {
        self.b_frames
    }

    /// The level the SPS says.
    pub fn level_idc(&self) -> u8 {
        match &self.headers {
            Headers::H264 { sps, .. } => sps.level_idc,
            Headers::Hevc { sps, .. } => sps.level_idc,
        }
    }

    /// The accelerator.
    pub fn accelerator(&self) -> &A {
        &self.accelerator
    }

    /// The accelerator, for a test to change how it works.
    #[cfg(test)]
    pub(crate) fn accelerator_mut(&mut self) -> &mut A {
        &mut self.accelerator
    }

    /// Encodes one frame and returns each frame that comes out, in decode
    /// order, with its own result: none while it waits as a B picture, or
    /// several when it ends a run. `Err` is a frame not taken: one whose
    /// time stamp does not follow the last, or in coding order gives no
    /// place ([`Self::takes`]), or that does not upload.
    pub fn encode(&mut self, frame: &InputFrame<'_>) -> Result<Vec<Coded<A::Error>>, A::Error> {
        let place = self.takes(frame)?;
        self.renew()?;
        let input = self.accelerator.upload(frame)?;
        Ok(self.push(input, frame, place))
    }

    /// [`Self::encode`] of a frame another device already wrote into `input`, an input of the
    /// accelerator's: `frame`'s times, key-frame demand and tag are taken, and its planes are not
    /// read. `Err` is a frame not taken, whose time stamp does not follow the last.
    pub fn encode_input(
        &mut self,
        input: A::Input,
        frame: &InputFrame<'_>,
    ) -> Result<Vec<Coded<A::Error>>, A::Error> {
        let place = self.takes(frame)?;
        self.renew()?;
        Ok(self.push(input, frame, place))
    }

    /// [`Self::encode`] of `frame` in place of the last picture coded, whose
    /// sample the caller drops (module doc): the same frame again, with its
    /// time stamp, coded with the same picture type, references, order count
    /// and decode time stamp, at the QP the settings give now. Its one sample
    /// comes out at once. `Err` is a frame not taken: where there is no last
    /// picture held to code again (none was coded since the stream began or
    /// a picture failed, or the stream has B pictures or a hard limit), its
    /// time stamp is not the last one's, it demands a key frame and the last
    /// picture is not one, or it does not upload. Then the last picture is
    /// gone with it, and the next frame is coded as an IDR picture.
    pub fn encode_in_place(
        &mut self,
        frame: &InputFrame<'_>,
    ) -> Result<Vec<Coded<A::Error>>, A::Error> {
        let held = self.held_for(frame)?;
        match self.accelerator.upload(frame) {
            Ok(input) => Ok(self.code_again(held, input, frame)),
            Err(error) => {
                self.start_again();
                Err(error)
            }
        }
    }

    /// [`Self::encode_in_place`] of a frame another device already wrote into
    /// `input`, an input of the accelerator's ([`Self::encode_input`]).
    pub fn encode_input_in_place(
        &mut self,
        input: A::Input,
        frame: &InputFrame<'_>,
    ) -> Result<Vec<Coded<A::Error>>, A::Error> {
        let held = self.held_for(frame)?;
        Ok(self.code_again(held, input, frame))
    }

    /// The held picture `frame` is coded in place of; `Err` where it cannot
    /// be ([`Self::encode_in_place`]), and the stream starts again.
    fn held_for(&mut self, frame: &InputFrame<'_>) -> Result<Held, A::Error> {
        let why = match self.held.take() {
            Some(held) if held.pts != frame.pts => format!(
                "a frame of PTS {} coded in place of PTS {}",
                frame.pts, held.pts
            ),
            Some(held) if frame.force_key_frame && held.frame_type != FrameType::Idr => {
                "a key frame coded in place of a picture that is not one".to_owned()
            }
            Some(held) => return Ok(held),
            None if self.b_frames > 0 => {
                "a frame coded in place in a stream with B pictures".into()
            }
            None if self.limit_rate.is_some() => {
                "a frame coded in place in a stream held to a hard limit".into()
            }
            None => "a frame coded in place of none".into(),
        };
        self.start_again();
        Err(Unsupported(why).into())
    }

    /// Starts the stream again where the caller dropped the last picture's
    /// sample: no picture is held to code in place, and the next frame is
    /// coded as an IDR picture.
    pub fn start_again(&mut self) {
        self.held = None;
        self.dpb.clear();
        self.restart = true;
    }

    /// Codes `frame`, in `input`, in place of `held` (module doc).
    fn code_again(
        &mut self,
        held: Held,
        input: A::Input,
        frame: &InputFrame<'_>,
    ) -> Vec<Coded<A::Error>> {
        let Held {
            frame_type,
            order,
            reference,
            forward,
            backward,
            pts,
            dts,
            before,
            picture: _,
        } = held;
        self.dpb = before.dpb;
        self.frame_num = before.frame_num;
        self.idr_pic_id = before.idr_pic_id;
        self.since_key = before.since_key;
        self.record = before.record;
        // Rate control goes with it again where it went with the last try,
        // and where it changed since.
        self.rate_control_changed |= before.rate_control_changed;
        // The last try's DTS.
        self.times.push(dts);
        let planned = Planned {
            frame: Pending {
                input,
                pts,
                duration: frame.duration,
                id: frame.id,
            },
            frame_type,
            order,
            reference,
            forward,
            backward,
        };
        self.encode_all(vec![planned])
    }

    /// Gives the accelerator the held picture as the stream's.
    fn keep_held(&mut self) {
        let Some(held) = self.held.take() else {
            return;
        };
        let p = held.picture;
        let parameter_sets: &[PackedUnit] = if p.frame_type == FrameType::Idr {
            &self.parameter_sets
        } else {
            &[]
        };
        self.accelerator.keep(&PictureParams {
            settings: &self.settings,
            headers: &self.headers,
            frame_type: p.frame_type,
            poc: p.poc,
            frame_num: p.frame_num,
            reference: p.reference,
            list0: p.list0,
            list1: p.list1,
            dpb: &p.dpb,
            retained: &p.retained,
            parameter_sets,
            slice_header: &p.slice_header,
            h264_slice: p.h264_slice.as_ref(),
            hevc_slice: p.hevc_slice.as_ref(),
            rate_control_changed: p.rate_control_changed,
        });
    }

    /// Whether `frame` is taken: in display order, where its time stamp
    /// follows the last frame's; in coding order, where its PTS is a whole
    /// number of its durations from 0, its place in display order, which
    /// this answers. `Err` where it is not.
    fn takes(&self, frame: &InputFrame<'_>) -> Result<Option<u64>, A::Error> {
        let pts = frame.pts;
        if self.coding.is_none() {
            if let Some(last) = self.last_pts {
                check(pts > last, || format!("PTS {pts} does not follow {last}"))?;
            }
            return Ok(None);
        }
        let duration = frame.duration;
        let place = (duration > 0 && pts.checked_rem(duration) == Some(0))
            .then(|| pts.checked_div(duration))
            .flatten()
            .and_then(|n| u64::try_from(n).ok());
        check(place.is_some(), || {
            format!("a frame in coding order at PTS {pts}, of duration {duration}, has no place")
        })?;
        Ok(place)
    }

    /// In coding order, the DTS of the sample of `frame`, the next frame in:
    /// one duration after the last sample's, the first one duration before
    /// its PTS, so that a reference sent one frame ahead of its place, as
    /// the SPS allows, decodes before it shows and a B picture after it its
    /// DTS comes no later than its PTS, as Apple's encoders stamp a stream
    /// that reorders one frame.
    fn coded_dts(&mut self, frame: &InputFrame<'_>) -> i64 {
        let dts = (self.next_coded_dts).unwrap_or_else(|| frame.pts.saturating_sub(frame.duration));
        self.next_coded_dts = Some(dts.saturating_add(frame.duration));
        dts
    }

    /// Takes `frame`, in `input`, at `place` in display order where it
    /// comes in coding order, and encodes what its plan gives.
    fn push(
        &mut self,
        input: A::Input,
        frame: &InputFrame<'_>,
        place: Option<u64>,
    ) -> Vec<Coded<A::Error>> {
        self.keep_held();
        self.last_pts = Some(frame.pts);
        let dts = match place {
            Some(_) => self.coded_dts(frame),
            None => frame.pts,
        };
        self.times.push(dts);
        let pending = Pending {
            input,
            pts: frame.pts,
            duration: frame.duration,
            id: frame.id,
        };
        let force = frame.force_key_frame || core::mem::take(&mut self.restart);
        let planned = match (&mut self.coding, place) {
            (Some(coding), Some(place)) => vec![coding.push(pending, place, frame.pts, force)],
            _ => self.planner.push(pending, frame.pts, force),
        };
        self.encode_all(planned)
    }

    /// Encodes the frames still waiting and returns each with its own
    /// result, and gives the accelerator the last picture held (module doc).
    /// Frames may follow: the next starts a new run.
    pub fn flush(&mut self) -> Vec<Coded<A::Error>> {
        self.keep_held();
        let planned = self.planner.flush();
        self.encode_all(planned)
    }

    /// Encodes the planned pictures in order, each with its own result.
    /// Those coded before one that fails keep their samples. The failed
    /// one has its error, and the rest of the run, which may predict from
    /// it, are lost with it, never coded. Then the references are dropped,
    /// each lost picture's decode time stamp is taken so the next samples'
    /// stay in step, and the next frame is coded as an IDR picture, so that
    /// one failed picture does not fail every picture to the next key
    /// frame.
    fn encode_all(&mut self, planned: Vec<Planned<Pending<A::Input>>>) -> Vec<Coded<A::Error>> {
        let mut coded = Vec::with_capacity(planned.len());
        let mut failed = false;
        for picture in planned {
            let id = picture.frame.id;
            if failed {
                self.times.next_dts();
                coded.push(Err(FailedSample { id, error: None }));
                continue;
            }
            match self.encode_planned(picture) {
                Ok(sample) => coded.push(Ok(sample)),
                Err(error) => {
                    self.times.next_dts();
                    // A picture held before it failed is not the stream's.
                    self.start_again();
                    failed = true;
                    coded.push(Err(FailedSample {
                        id,
                        error: Some(error),
                    }));
                }
            }
        }
        coded
    }

    /// Changes the bitrate or QPs from the next picture. The mode cannot
    /// change: the driver's configuration is made for one.
    pub fn set_rate_control(&mut self, rate_control: RateControl) -> Result<(), A::Error> {
        check(
            core::mem::discriminant(&rate_control)
                == core::mem::discriminant(&self.settings.rate_control),
            || "rate control cannot change mode mid-stream".into(),
        )?;
        let mut settings = self.settings.clone();
        settings.rate_control = rate_control;
        check_settings(&settings)?;
        if let (Some(rate), Some((average, peak))) = (&mut self.limit_rate, rates(rate_control)) {
            // The limit follows the peak, so that a new limit holds from
            // here.
            rate.set_rates(average, hard_limit(&settings, peak)?);
        }
        self.settings = settings;
        self.rate_control_changed = true;
        Ok(())
    }

    /// Changes the expected frame rate that rate control budgets by. The
    /// SPS keeps its timing, which says frames may come at any rate.
    pub fn set_frame_rate(&mut self, frame_rate: FrameRate) -> Result<(), A::Error> {
        check(
            frame_rate.numerator > 0 && frame_rate.denominator > 0,
            || "a frame rate of 0".into(),
        )?;
        self.settings.frame_rate = frame_rate;
        if let Some(rate) = &mut self.limit_rate {
            rate.set_frame_rate(frame_rate.as_f64());
        }
        self.rate_control_changed = true;
        Ok(())
    }

    /// Changes the key-frame interval from the next frame.
    pub fn set_key_frame_interval(&mut self, frames: Option<u32>, duration: Option<i64>) {
        self.settings.key_frame_interval = frames;
        self.settings.key_frame_interval_duration = duration;
        self.planner.set_key_frame_interval(frames, duration);
        if let Some(coding) = &mut self.coding {
            coding.set_interval(frames, duration);
        }
    }

    /// Says whether the P pictures from the next frame on are disposable:
    /// pictures no other predicts from (`nal_ref_idc` 0 in H.264). A key
    /// frame is a reference either way. A stream with B pictures or in coding
    /// order, which choose their own, takes no notice.
    pub fn set_disposable(&mut self, disposable: bool) {
        self.planner.set_disposable(disposable);
    }

    fn reference(&self, number: Option<u64>) -> Result<Option<ReferencePicture>, Unsupported> {
        match number {
            None => Ok(None),
            Some(number) => self
                .dpb
                .iter()
                .find(|r| r.number == number)
                .copied()
                .map(Some)
                .ok_or_else(|| Unsupported(format!("reference {number} is not held"))),
        }
    }

    fn qp(&self, frame_type: FrameType) -> u8 {
        match self.settings.rate_control {
            RateControl::ConstantQp {
                intra,
                predicted,
                bidirectional,
            } => match frame_type {
                FrameType::Idr => intra,
                FrameType::P => predicted,
                FrameType::B => bidirectional,
            },
            _ => PPS_QP,
        }
    }

    /// Pictures to the next planned key frame, counting the next: by the
    /// interval in frames, or in time at the expected frame rate, whichever
    /// comes first; none where neither is set.
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "ticks as a float, and a count of frames clamped to a u32's range"
    )]
    fn remaining(&self) -> Option<u32> {
        let s = &self.settings;
        let by_time = s.key_frame_interval_duration.map(|ticks| {
            let seconds = ticks as f64 / f64::from(s.timescale);
            (seconds * s.frame_rate.as_f64())
                .floor()
                .clamp(1.0, f64::from(u32::MAX)) as u32
        });
        let interval = match (s.key_frame_interval, by_time) {
            (Some(frames), Some(time)) => frames.min(time),
            (frames, time) => frames.or(time)?,
        };
        Some(interval.saturating_sub(self.since_key).max(1))
    }

    /// A picture's order count and slice header, at `at`'s QP.
    fn slice_header(
        &self,
        at: &SliceAt,
    ) -> Result<
        (
            i32,
            Option<h264::SliceHeader>,
            Option<hevc::SliceHeader>,
            PackedUnit,
        ),
        Unsupported,
    > {
        let SliceAt {
            frame_type,
            reference,
            order,
            frame_num,
            idr_pic_id,
            list0,
            list1,
            qp,
        } = *at;
        // A QP less the PPS's: two u8s' difference fits an i32.
        let qp_delta = |init: u8| {
            i32::from(qp)
                .checked_sub(i32::from(init))
                .ok_or_else(|| Unsupported::overflow("slice_qp_delta"))
        };
        match &self.headers {
            Headers::H264 { pps, .. } => {
                // TopFieldOrderCnt, and BottomFieldOrderCnt with it: within
                // 32 bits at gop::MAX_ORDER.
                let poc = order
                    .checked_mul(2)
                    .ok_or_else(|| Unsupported::overflow("TopFieldOrderCnt"))?;
                let slice = h264::SliceHeader {
                    slice_type: match frame_type {
                        FrameType::Idr => h264::SliceType::I,
                        FrameType::P => h264::SliceType::P,
                        FrameType::B => h264::SliceType::B,
                    },
                    idr: frame_type == FrameType::Idr,
                    // A B picture is never a reference; a P picture in
                    // coding order, or a disposable one, may not be one.
                    nal_ref_idc: match (frame_type, reference) {
                        (_, false) => 0,
                        (FrameType::Idr, true) => 3,
                        (FrameType::P | FrameType::B, true) => 2,
                    },
                    frame_num,
                    idr_pic_id,
                    pic_order_cnt_lsb: poc.cast_unsigned()
                        & ((1 << (h264::LOG2_MAX_PIC_ORDER_CNT_LSB_MINUS4 + 4)) - 1),
                    slice_qp_delta: qp_delta(pps.pic_init_qp)?,
                };
                let (raw, bits) = slice.to_bits(pps)?;
                let packed = PackedUnit::slice(&raw, 1, bits)?;
                Ok((poc, Some(slice), None, packed))
            }
            Headers::Hevc { sps, pps } => {
                let poc = order;
                let slice = hevc::SliceHeader {
                    nal_unit_type: if frame_type == FrameType::Idr {
                        hevc::nal_type::IDR_W_RADL
                    } else {
                        hevc::nal_type::TRAIL_R
                    },
                    slice_type: match (frame_type, list1) {
                        (FrameType::Idr, _) => hevc::SliceType::I,
                        (FrameType::P, None) => hevc::SliceType::P,
                        // A P picture's too, from both lists.
                        _ => hevc::SliceType::B,
                    },
                    pic_order_cnt_lsb: poc.cast_unsigned()
                        & ((1 << (hevc::LOG2_MAX_PIC_ORDER_CNT_LSB_MINUS4 + 4)) - 1),
                    references: [list0, list1.filter(|_| frame_type == FrameType::B)]
                        .iter()
                        .flatten()
                        .map(|r| r.poc.checked_sub(poc))
                        .collect::<Option<_>>()
                        .ok_or_else(|| Unsupported::overflow("a reference's POC distance"))?,
                    slice_qp_delta: qp_delta(pps.init_qp)?,
                    max_num_merge_cand: MAX_NUM_MERGE_CAND,
                };
                let raw = slice.to_bytes(sps)?;
                // byte_alignment() ends it on a byte.
                let bits = (raw.len().checked_mul(8))
                    .ok_or_else(|| Unsupported::overflow("the slice header's length"))?;
                let packed = PackedUnit::slice(&raw, 2, bits)?;
                Ok((poc, None, Some(slice), packed))
            }
        }
    }

    fn encode_planned(
        &mut self,
        planned: Planned<Pending<A::Input>>,
    ) -> Result<EncodedSample, A::Error> {
        let Planned {
            frame,
            frame_type,
            order,
            reference,
            forward,
            backward,
        } = planned;
        // Held back from the accelerator's stream (module doc).
        let hold = self.b_frames == 0 && self.limit_rate.is_none();
        let before = hold.then(|| Before {
            dpb: self.dpb.clone(),
            frame_num: self.frame_num,
            idr_pic_id: self.idr_pic_id,
            since_key: self.since_key,
            rate_control_changed: self.rate_control_changed,
            record: self.record.clone(),
        });
        if frame_type == FrameType::Idr {
            self.dpb.clear();
            self.frame_num = 0;
            self.since_key = 0;
        }
        let list0 = self.reference(forward)?;
        let list1 = match frame_type {
            FrameType::P if self.both_lists => list0,
            _ => self.reference(backward)?,
        };
        let dts = self.times.peek();
        let mut qp = match &self.limit_rate {
            Some(rate) => rate.plan(frame_type, self.remaining(), dts),
            None => self.qp(frame_type),
        };
        let planned_order = order;
        // At most gop::MAX_ORDER, so within an i32.
        let order =
            i32::try_from(order).map_err(|_| Unsupported::overflow("a picture's order count"))?;
        let frame_num = self.frame_num;
        let idr_pic_id = self.idr_pic_id;
        let slice = |qp| SliceAt {
            frame_type,
            reference: reference.is_some(),
            order,
            frame_num,
            idr_pic_id,
            list0,
            list1,
            qp,
        };
        let poc = self.slice_header(&slice(qp))?.0;
        let dpb: Vec<ReferencePicture> = self.dpb.iter().copied().collect();
        let mut after = self.dpb.clone();
        let this = reference.map(|number| ReferencePicture {
            number,
            poc,
            frame_num,
        });
        if let Some(this) = this {
            after.push_back(this);
            while after.len() > self.max_references {
                after.pop_front();
            }
        }
        let retained: Vec<u64> = after.iter().map(|r| r.number).collect();
        let parameter_sets: &[PackedUnit] = if frame_type == FrameType::Idr {
            &self.parameter_sets
        } else {
            &[]
        };
        // The tries after the first.
        let mut retries = 1..LIMIT_TRIES;
        let (coded, unkept) = loop {
            let (_, h264_slice, hevc_slice, slice_header) = self.slice_header(&slice(qp))?;
            let picture = PictureParams {
                settings: &self.settings,
                headers: &self.headers,
                frame_type,
                poc,
                frame_num,
                reference,
                list0,
                list1,
                dpb: &dpb,
                retained: &retained,
                parameter_sets,
                slice_header: &slice_header,
                h264_slice: h264_slice.as_ref(),
                hevc_slice: hevc_slice.as_ref(),
                rate_control_changed: self.rate_control_changed,
            };
            let coded = self.accelerator.encode(&frame.input, &picture)?;
            if let Some(rate) = &mut self.limit_rate {
                // The access unit's bits, parameter sets and start codes
                // included, which a sample's length prefixes match.
                let bits = bits_of(&coded);
                if bits > rate.allowance(dts)
                    && retries.next().is_some()
                    && let Some(next) = rate.retry(frame_type, qp, bits, dts)
                {
                    qp = next;
                    continue;
                }
                rate.coded(frame_type, qp, bits, dts);
            }
            if hold {
                break (coded, Some((slice_header, h264_slice, hevc_slice)));
            }
            self.accelerator.keep(&picture);
            break (coded, None);
        };
        if let (Some(before), Some((slice_header, h264_slice, hevc_slice))) = (before, unkept) {
            self.held = Some(Held {
                frame_type,
                order: planned_order,
                reference,
                forward,
                backward,
                pts: frame.pts,
                dts,
                before,
                picture: Unkept {
                    frame_type,
                    poc,
                    frame_num,
                    reference,
                    list0,
                    list1,
                    dpb,
                    retained,
                    slice_header,
                    h264_slice,
                    hevc_slice,
                    rate_control_changed: self.rate_control_changed,
                },
            });
        }
        self.rate_control_changed = false;
        self.since_key = self.since_key.saturating_add(1);
        self.dpb = after;
        // frame_num counts references modulo MaxFrameNum (7.4.3), and
        // idr_pic_id goes round its range, 0 to 65535: each is under its
        // modulus, so the add never wraps.
        if this.is_some() {
            self.frame_num =
                frame_num.wrapping_add(1) % (1 << (h264::LOG2_MAX_FRAME_NUM_MINUS4 + 4));
        }
        if frame_type == FrameType::Idr {
            self.idr_pic_id = idr_pic_id.wrapping_add(1) % 65_536;
        }
        let data = self
            .record
            .sample_data(&coded, frame_type == FrameType::Idr)?;
        let configuration = self.record.take_due();
        Ok(EncodedSample {
            id: frame.id,
            data,
            pts: frame.pts,
            dts: self.times.next_dts(),
            duration: frame.duration,
            frame_type,
            is_sync: frame_type == FrameType::Idr,
            depends_on_others: frame_type != FrameType::Idr,
            is_depended_on: reference.is_some(),
            configuration,
        })
    }
}

/// The bits of `coded`, as a float, as the rate control counts them.
#[expect(clippy::as_conversions, reason = "a length as a float")]
fn bits_of(coded: &[u8]) -> f64 {
    coded.len() as f64 * 8.0
}

/// The packed parameter sets of a stream, and its units for the record.
fn parameter_sets(headers: &Headers) -> Result<(Vec<PackedUnit>, Vec<Vec<u8>>), Unsupported> {
    let units: Vec<(PackedKind, Vec<u8>)> = match headers {
        Headers::H264 { sps, pps } => vec![
            (PackedKind::Sequence, sps.to_nal()?),
            (PackedKind::Picture, pps.to_nal()?),
        ],
        Headers::Hevc { sps, pps } => vec![
            (PackedKind::Sequence, sps.vps_nal()),
            (PackedKind::Sequence, sps.sps_nal()?),
            (PackedKind::Picture, pps.to_nal()?),
        ],
    };
    let packed = units
        .iter()
        .map(|(kind, unit)| PackedUnit::whole(*kind, unit))
        .collect::<Result<_, _>>()?;
    Ok((packed, units.into_iter().map(|(_, unit)| unit).collect()))
}

/// The encoder's tests, and their fake accelerator.
#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::codec::encode::gop::MAX_ORDER;
    use crate::codec::encode::{ColourDescription, Plane};

    /// Records what it is asked, and writes what a driver that honours the
    /// packed headers would: the parameter sets, then a slice of the
    /// packed header's bytes and some data.
    /// A picture as the fake saw it: type, POC, the POCs of its two
    /// references, the references held after it, and whether rate control
    /// went with it.
    type Seen = (FrameType, i32, Option<i32>, Option<i32>, Vec<u64>, bool);

    /// An accelerator that records each picture it is given (module doc).
    #[derive(Default)]
    pub(crate) struct Fake {
        uploads: u64,
        pictures: Vec<Seen>,
        /// Replaces the first parameter set the hardware writes.
        own_sps: Option<Vec<u8>>,
        /// The encode calls so far, and the one that fails, counted from 0.
        calls: usize,
        fail_call: Option<usize>,
        /// The bytes of slice data a picture takes, by its type and QP;
        /// none for five.
        sizes: Option<fn(FrameType, u8) -> usize>,
        /// Each kept picture's QP, as its slice header says.
        qps: Vec<u8>,
        /// Each kept picture's `pic_order_cnt_lsb`, as its slice header
        /// says.
        lsbs: Vec<u32>,
        /// Each kept H.264 picture's `nal_ref_idc`, as its slice header
        /// says.
        ref_idcs: Vec<u8>,
        /// Each kept H.264 picture's `frame_num`, as its slice header says.
        frame_nums: Vec<u32>,
        /// Whether the stream was configured for QPs the encoder picks.
        picture_qp: bool,
        /// The encode call that runs past its deadline, counted from 0; then
        /// whether the hardware is done with it, until configured again; and
        /// the times it was configured.
        stall_call: Option<usize>,
        late: Option<bool>,
        configured: usize,
    }

    impl Accelerator for Fake {
        type Input = u64;
        type Error = Unsupported;

        fn configure(&mut self, stream: &StreamParams<'_>) -> Result<(), Unsupported> {
            self.picture_qp = stream.picture_qp;
            self.late = None;
            self.configured += 1;
            Ok(())
        }

        fn renew(&mut self) -> bool {
            self.late == Some(true)
        }

        fn upload(&mut self, _: &InputFrame<'_>) -> Result<u64, Unsupported> {
            check(self.late.is_none(), || "an earlier picture is late".into())?;
            self.uploads += 1;
            Ok(self.uploads)
        }

        fn encode(&mut self, _: &u64, p: &PictureParams<'_>) -> Result<Vec<u8>, Unsupported> {
            self.calls += 1;
            if self.stall_call == Some(self.calls - 1) {
                self.late = Some(false);
                return Err(Unsupported("the picture is late".into()));
            }
            if self.fail_call == Some(self.calls - 1) {
                return Err(Unsupported("the picture fails".into()));
            }
            let mut out = Vec::new();
            for (n, unit) in p.parameter_sets.iter().enumerate() {
                match (&self.own_sps, n) {
                    (Some(sps), 0) => {
                        out.extend_from_slice(&nal::START_CODE);
                        out.extend_from_slice(sps);
                    }
                    _ => out.extend_from_slice(&unit.data),
                }
            }
            out.extend_from_slice(&p.slice_header.data[..p.slice_header.bits.div_ceil(8)]);
            match self.sizes {
                Some(size) => out.resize(out.len() + size(p.frame_type, qp_of(p)), 0x55),
                None => out.extend_from_slice(&[0x55, 0xaa, 0x80, 0, 0]),
            }
            Ok(out)
        }

        fn keep(&mut self, p: &PictureParams<'_>) {
            self.pictures.push((
                p.frame_type,
                p.poc,
                p.list0.map(|r| r.poc),
                p.list1.map(|r| r.poc),
                p.retained.to_vec(),
                p.rate_control_changed,
            ));
            self.qps.push(qp_of(p));
            let lsb = match (p.h264_slice, p.hevc_slice) {
                (Some(slice), _) => slice.pic_order_cnt_lsb,
                (_, Some(slice)) => slice.pic_order_cnt_lsb,
                _ => 0,
            };
            self.lsbs.push(lsb);
            if let Some(slice) = p.h264_slice {
                self.ref_idcs.push(slice.nal_ref_idc);
                self.frame_nums.push(slice.frame_num);
            }
        }
    }

    /// A picture's QP, as its slice header says.
    fn qp_of(p: &PictureParams<'_>) -> u8 {
        let qp = match (p.headers, p.h264_slice, p.hevc_slice) {
            (Headers::H264 { pps, .. }, Some(slice), _) => {
                i32::from(pps.pic_init_qp) + slice.slice_qp_delta
            }
            (Headers::Hevc { pps, .. }, _, Some(slice)) => {
                i32::from(pps.init_qp) + slice.slice_qp_delta
            }
            _ => 0,
        };
        u8::try_from(qp).unwrap_or(0)
    }

    /// A driver like radeonsi: a constant QP, CBR and VBR but not QVBR, two
    /// references in list 0 and one in list 1, 128x128 to 4096x4096.
    pub(crate) fn limits() -> DriverLimits {
        DriverLimits {
            constant_qp: true,
            constant_bit_rate: true,
            variable_bit_rate: true,
            quality_variable_bit_rate: false,
            max_l0: 2,
            max_l1: 1,
            both_lists: false,
            min_width: 128,
            min_height: 128,
            max_width: 4096,
            max_height: 4096,
            width_alignment: 1,
            height_alignment: 1,
            hevc_tools: Some(hevc::Tools {
                log2_min_cb_size: 3,
                log2_ctb_size: 6,
                log2_min_tb_size: 2,
                log2_max_tb_size: 5,
                max_transform_hierarchy_depth_inter: 0,
                max_transform_hierarchy_depth_intra: 0,
                amp: true,
                sao: true,
                strong_intra_smoothing: true,
                transform_skip: true,
                cu_qp_delta: true,
                cu_qp_delta_required: false,
                constrained_intra_pred: false,
            }),
        }
    }

    fn frame(n: u32, force: bool) -> InputFrame<'static> {
        InputFrame {
            planes: [
                Plane {
                    data: &[],
                    bytes_per_row: 0,
                },
                Plane {
                    data: &[],
                    bytes_per_row: 0,
                },
            ],
            pts: i64::from(n) * 3000,
            duration: 3000,
            force_key_frame: force,
            id: u64::from(n),
        }
    }

    /// The samples of frames that all encoded, or the first error.
    fn samples(coded: Vec<Coded<Unsupported>>) -> Result<Vec<EncodedSample>, Unsupported> {
        coded
            .into_iter()
            .map(|coded| {
                coded.map_err(|failed| {
                    failed
                        .error
                        .unwrap_or_else(|| Unsupported(format!("frame {} was lost", failed.id)))
                })
            })
            .collect()
    }

    fn run(
        settings: EncoderSettings,
        frames: u32,
    ) -> Result<(Vec<EncodedSample>, Fake), Unsupported> {
        let mut encoder = Encoder::new(Fake::default(), settings, &limits())?;
        let mut coded = Vec::new();
        for n in 0..frames {
            coded.extend(encoder.encode(&frame(n, n == 7))?);
        }
        coded.extend(encoder.flush());
        let Encoder { accelerator, .. } = encoder;
        Ok((samples(coded)?, accelerator))
    }

    /// Each frame that came out, by its tag: `Ok` with its sample, or its
    /// failure, `Some` with its own error and `None` for one lost with it.
    type Outcome = (u64, Result<(), Option<Unsupported>>);

    fn outcomes(coded: &[Coded<Unsupported>]) -> Vec<Outcome> {
        coded
            .iter()
            .map(|coded| match coded {
                Ok(sample) => (sample.id, Ok(())),
                Err(failed) => (failed.id, Err(failed.error.clone())),
            })
            .collect()
    }

    #[test]
    fn h264_with_b_pictures_comes_out_in_decode_order() -> Result<(), Unsupported> {
        let mut settings = EncoderSettings::new(Profile::H264High, 1920, 1080);
        settings.key_frame_interval = Some(30);
        settings.colour = Some(ColourDescription {
            primaries: 1,
            transfer: 1,
            matrix: 1,
        });
        let (samples, fake) = run(settings, 10)?;
        let order: Vec<u64> = samples.iter().map(|s| s.id).collect();
        // One B picture a run; frame 7 is forced, with nothing waiting.
        assert_eq!(order, [0, 2, 1, 4, 3, 6, 5, 7, 9, 8]);
        let types: Vec<FrameType> = samples.iter().map(|s| s.frame_type).collect();
        use FrameType::{B, Idr, P};
        assert_eq!(types, [Idr, P, B, P, B, P, B, Idr, P, B]);
        // Each DTS is the PTS of the frame sent in its place.
        let dts: Vec<i64> = samples.iter().map(|s| s.dts).collect();
        assert_eq!(dts, (0..10).map(|n| n * 3000).collect::<Vec<_>>());
        assert!(samples[2].dts > samples[2].pts);
        for s in &samples {
            assert_eq!(s.is_sync, s.frame_type == Idr);
            assert_eq!(s.is_depended_on, s.frame_type != B);
            assert_eq!(s.depends_on_others, s.frame_type != Idr);
            // The sample holds the slice alone, length-prefixed.
            let units = nal::length_prefixed_units(&s.data).unwrap_or_default();
            assert_eq!(units.len(), 1);
        }
        assert!(samples[0].configuration.is_some());
        assert!(samples[1..].iter().all(|s| s.configuration.is_none()));
        // B picture 1 predicts from 0 and 2 (POCs 0 and 4).
        assert_eq!(fake.pictures[2].1, 2);
        assert_eq!(fake.pictures[2].2, Some(0));
        assert_eq!(fake.pictures[2].3, Some(4));
        // Rate control goes with the first picture only.
        assert!(fake.pictures[0].5);
        assert!(fake.pictures[1..].iter().all(|p| !p.5));
        // Two references at most are held.
        assert!(fake.pictures.iter().all(|p| p.4.len() <= 2));
        Ok(())
    }

    #[test]
    fn a_failed_picture_restarts_the_stream_at_the_next_frame() -> Result<(), Unsupported> {
        use FrameType::{B, Idr, P};
        let failed = || Err(Some(Unsupported("the picture fails".into())));
        // P pictures only: picture 3 fails, and comes out with its error.
        // The frame after it is coded as an IDR picture, where it would
        // have been a P picture predicting from the lost one.
        let mut settings = EncoderSettings::new(Profile::H264Main, 640, 360);
        settings.key_frame_interval = Some(30);
        settings.allow_frame_reordering = false;
        let fake = Fake {
            fail_call: Some(3),
            ..Fake::default()
        };
        let mut encoder = Encoder::new(fake, settings, &limits())?;
        let mut coded = Vec::new();
        for n in 0..7 {
            coded.extend(encoder.encode(&frame(n, false))?);
        }
        let ok = || Ok(());
        assert_eq!(
            outcomes(&coded),
            [
                (0, ok()),
                (1, ok()),
                (2, ok()),
                (3, failed()),
                (4, ok()),
                (5, ok()),
                (6, ok())
            ]
        );
        let samples: Vec<EncodedSample> = coded.into_iter().filter_map(Result::ok).collect();
        let types: Vec<FrameType> = samples.iter().map(|s| s.frame_type).collect();
        assert_eq!(types, [Idr, P, P, Idr, P, P]);
        assert!(samples.iter().all(|s| s.dts == s.pts));
        // With B pictures: the run of P picture 2 and B picture 1 fails at
        // its P picture, which has its error, and B picture 1, which
        // predicts from it, is lost with it. Frame 3 restarts, and the
        // decode time stamps after it stay those of a stream without the
        // two.
        let mut settings = EncoderSettings::new(Profile::H264High, 640, 360);
        settings.key_frame_interval = Some(30);
        settings.allow_frame_reordering = true;
        let fake = Fake {
            fail_call: Some(1),
            ..Fake::default()
        };
        let mut encoder = Encoder::new(fake, settings.clone(), &limits())?;
        let mut coded = Vec::new();
        for n in 0..7 {
            coded.extend(encoder.encode(&frame(n, false))?);
        }
        coded.extend(encoder.flush());
        assert_eq!(
            outcomes(&coded),
            [
                (0, ok()),
                (2, failed()),
                (1, Err(None)),
                (3, ok()),
                (5, ok()),
                (4, ok()),
                (6, ok())
            ]
        );
        let samples: Vec<EncodedSample> = coded.into_iter().filter_map(Result::ok).collect();
        let types: Vec<FrameType> = samples.iter().map(|s| s.frame_type).collect();
        assert_eq!(types, [Idr, Idr, P, B, P]);
        // Each lost picture's DTS is taken, so each sample's is still the
        // PTS of the frame sent in its place: frame 3's is its own, and B
        // picture 4's is frame 5's.
        let dts: Vec<i64> = samples.iter().map(|s| s.dts).collect();
        assert_eq!(dts, [0, 9000, 12000, 15000, 18000]);
        // The run's B picture fails after its P picture is coded: the P
        // picture keeps its sample, where the one result of the run lost it
        // too.
        let fake = Fake {
            fail_call: Some(2),
            ..Fake::default()
        };
        let mut encoder = Encoder::new(fake, settings, &limits())?;
        let mut coded = Vec::new();
        for n in 0..7 {
            coded.extend(encoder.encode(&frame(n, false))?);
        }
        coded.extend(encoder.flush());
        assert_eq!(
            outcomes(&coded),
            [
                (0, ok()),
                (2, ok()),
                (1, failed()),
                (3, ok()),
                (5, ok()),
                (4, ok()),
                (6, ok())
            ]
        );
        let samples: Vec<EncodedSample> = coded.into_iter().filter_map(Result::ok).collect();
        let types: Vec<FrameType> = samples.iter().map(|s| s.frame_type).collect();
        assert_eq!(types, [Idr, P, Idr, P, B, P]);
        let dts: Vec<i64> = samples.iter().map(|s| s.dts).collect();
        assert_eq!(dts, [0, 3000, 9000, 12000, 15000, 18000]);
        Ok(())
    }

    /// A picture that runs past its deadline fails, and so does each frame
    /// after it while the hardware still has it, the accelerator configured
    /// once. The first frame once the hardware is done has it configured
    /// again, and is an IDR picture that carries the rate control set
    /// meanwhile; the stream goes on from it, its times its frames' own and
    /// its configuration record not sent again. A late upload, after which no
    /// picture failed, starts it again the same way.
    #[test]
    fn a_late_picture_starts_the_stream_again_once_the_hardware_is_done() -> Result<(), Unsupported>
    {
        use FrameType::{Idr, P};
        let fake = Fake {
            stall_call: Some(2),
            ..Fake::default()
        };
        let mut settings = EncoderSettings::new(Profile::H264Main, 640, 360);
        settings.allow_frame_reordering = false;
        let mut encoder = Encoder::new(fake, settings, &limits())?;
        let mut coded = Vec::new();
        for n in 0..3 {
            coded.extend(encoder.encode(&frame(n, false))?);
        }
        assert!(matches!(coded.pop(), Some(Err(_))), "the late picture");
        for n in 3..5 {
            assert!(encoder.encode(&frame(n, false)).is_err(), "frame {n}");
        }
        encoder.set_rate_control(RateControl::VariableBitRate {
            average_bits_per_second: 2_000_000,
            peak_bits_per_second: 3_000_000,
        })?;
        assert_eq!(encoder.accelerator().configured, 1);
        encoder.accelerator_mut().late = Some(true);
        for n in 5..8 {
            coded.extend(encoder.encode(&frame(n, false))?);
        }
        encoder.accelerator_mut().late = Some(false);
        assert!(encoder.encode(&frame(8, false)).is_err(), "a late upload");
        encoder.accelerator_mut().late = Some(true);
        coded.extend(encoder.encode(&frame(9, false))?);
        drop(encoder.flush());
        let samples = samples(coded)?;
        let types: Vec<FrameType> = samples.iter().map(|s| s.frame_type).collect();
        assert_eq!(types, [Idr, P, Idr, P, P, Idr]);
        assert!(samples.iter().all(|s| s.dts == s.pts));
        assert!(samples[1..].iter().all(|s| s.configuration.is_none()));
        let fake = encoder.accelerator();
        assert_eq!(fake.configured, 3);
        // The picture held as the late upload came is not the stream's.
        let changed: Vec<bool> = fake.pictures.iter().map(|p| p.5).collect();
        assert_eq!(changed, [true, false, true, false, false]);
        Ok(())
    }

    #[test]
    fn the_record_follows_the_hardwares_parameter_sets() -> Result<(), Unsupported> {
        let settings = EncoderSettings::new(Profile::H264Main, 640, 360);
        let mut encoder = Encoder::new(Fake::default(), settings.clone(), &limits())?;
        let ours = encoder.configuration();
        let first = samples(encoder.encode(&frame(0, false))?)?;
        assert_eq!(first[0].configuration.as_deref(), Some(&ours[..]));
        // A driver that writes its own SPS: the record is made of it.
        let mut other = settings;
        other.level = Some(51);
        let Headers::H264 { sps, .. } = Encoder::new(Fake::default(), other, &limits())?.headers
        else {
            return Err(Unsupported("not H.264".into()));
        };
        let fake = Fake {
            own_sps: Some(sps.to_nal()?),
            ..Fake::default()
        };
        let mut encoder = Encoder::new(
            fake,
            EncoderSettings::new(Profile::H264Main, 640, 360),
            &limits(),
        )?;
        let first = samples(encoder.encode(&frame(0, false))?)?;
        let record = first[0].configuration.clone().unwrap_or_default();
        assert_eq!(record[3], 51);
        assert_eq!(&encoder.configuration()[..], &record[..]);
        Ok(())
    }

    /// A coded size, and the rectangle an SPS shows: x, y, width and height.
    type Shown = ((u32, u32), (u32, u32, u32, u32));

    /// The coded size of an encoder of `profile` at `width` x `height`, under a driver that
    /// states the alignment `(width, height)`, and the rectangle its SPS shows, as a decoder's
    /// parser reads it.
    fn shown(
        profile: Profile,
        (width, height): (u32, u32),
        alignment: (u32, u32),
    ) -> Result<Shown, Unsupported> {
        let limits = DriverLimits {
            width_alignment: alignment.0,
            height_alignment: alignment.1,
            ..limits()
        };
        let encoder = Encoder::new(
            Fake::default(),
            EncoderSettings::new(profile, width, height),
            &limits,
        )?;
        let rect = match &encoder.headers {
            Headers::Hevc { sps, .. } => crate::codec::hevc::sps::Sps::parse(&sps.sps_nal()?)
                .expect("our SPS parses")
                .crop_rect(),
            Headers::H264 { sps, .. } => crate::codec::h264::sps::Sps::parse(&sps.to_nal()?)
                .expect("our SPS parses")
                .crop_rect(),
        };
        Ok((encoder.coded_size(), rect))
    }

    /// The coded size is a multiple of the codec's block and of the alignment the driver
    /// states, and the SPS's window (HEVC) or crop (H.264) takes the rest off: a decoder shows
    /// the asked rectangle. With none stated, the codec's block alone, as before.
    #[test]
    fn the_coded_size_follows_the_drivers_alignment_and_the_sps_shows_the_asked_size()
    -> Result<(), Unsupported> {
        // radeonsi's answers for HEVC (64x16) and H.264 (16x16) on an RX 550 and a Radeon 780M
        // (jobs 85418, 85437); iHD states none (job 85417).
        let cases = [
            (Profile::HevcMain, (1920, 1080), (64, 16), (1920, 1088)),
            (Profile::HevcMain10, (1920, 1080), (64, 16), (1920, 1088)),
            (Profile::HevcMain, (1366, 768), (64, 16), (1408, 768)),
            (Profile::HevcMain, (1366, 766), (64, 16), (1408, 768)),
            (Profile::HevcMain, (1920, 1080), (1, 1), (1920, 1080)),
            (Profile::HevcMain, (1366, 766), (1, 1), (1368, 768)),
            (Profile::H264High, (1920, 1080), (16, 16), (1920, 1088)),
            (Profile::H264High, (1366, 766), (16, 16), (1376, 768)),
            (Profile::H264High, (1366, 766), (1, 1), (1376, 768)),
        ];
        for (profile, size, alignment, coded) in cases {
            let at = format!("{profile:?} at {size:?}, the driver's alignment {alignment:?}");
            let (got, rect) = shown(profile, size, alignment)?;
            assert_eq!(got, coded, "{at}: the coded size");
            assert_eq!(rect, (0, 0, size.0, size.1), "{at}: what the SPS shows");
        }
        Ok(())
    }

    /// Frames at `places` in display order, sent in the order given, with
    /// a key frame forced at the frames of `keys` (by their place in the
    /// list), through an encoder of `settings` in coding order: each result,
    /// and the fake once flushed.
    fn in_coding_order(
        mut settings: EncoderSettings,
        places: &[u32],
        keys: &[usize],
    ) -> Result<(Vec<EncodedSample>, Fake), Unsupported> {
        settings.coding_order = true;
        let mut encoder = Encoder::new(Fake::default(), settings, &limits())?;
        let mut coded = Vec::new();
        for (n, &place) in places.iter().enumerate() {
            coded.extend(encoder.encode(&frame(place, keys.contains(&n)))?);
        }
        coded.extend(encoder.flush());
        let Encoder { accelerator, .. } = encoder;
        Ok((samples(coded)?, accelerator))
    }

    /// A level asked for that does not hold the stream's size is raised in its SPS, and the
    /// stream is coded: a macOS guest that mirrors its screen asks 2880x1620 at H.264's 4.1.
    #[test]
    fn a_stream_asked_at_a_level_too_low_is_coded_at_one_that_holds_it() -> Result<(), Unsupported>
    {
        let level = |profile, asked| -> Result<u8, Unsupported> {
            let mut settings = EncoderSettings::new(profile, 2880, 1620);
            settings.level = Some(asked);
            let (samples, _) = in_coding_order(settings, &[0, 1], &[])?;
            assert_eq!(samples.len(), 2);
            let record = samples[0].configuration.clone().unwrap_or_default();
            // AVCLevelIndication (ISO/IEC 14496-15, 5.3.3.1) and general_level_idc (8.3.3.1).
            let at = match profile.codec() {
                Codec::H264 => 3,
                Codec::Hevc => 12,
            };
            (record.get(at).copied()).ok_or_else(|| Unsupported("the record's level".into()))
        };
        assert_eq!(level(Profile::H264High, 41)?, 50);
        assert_eq!(level(Profile::H264High, 51)?, 51);
        assert_eq!(level(Profile::HevcMain, 120)?, 150);
        assert_eq!(level(Profile::HevcMain, 153)?, 153);
        Ok(())
    }

    /// AppleGVA's frames with reordering allowed, as its encoders send them:
    /// each reference before the B picture shown ahead of it (I0 P2 B1 P4
    /// B3 P6 B5 P7, measured on the Mac's own encoders, oracle job
    /// 86942). Each picture's order count follows its place in
    /// display order, each B picture between the references either side of
    /// it, which nothing predicts from; the SPS says one frame may come out
    /// of display order; and each sample comes out as its frame goes in,
    /// its DTS one frame after the last, the first one frame before its PTS.
    #[test]
    fn h264_frames_in_coding_order_keep_their_places() -> Result<(), Unsupported> {
        use FrameType::{B, Idr, P};
        let places = [0, 2, 1, 4, 3, 6, 5, 7];
        let mut settings = EncoderSettings::new(Profile::H264High, 640, 360);
        settings.key_frame_interval = None;
        let (samples, fake) = in_coding_order(settings, &places, &[])?;
        let ids: Vec<u64> = samples.iter().map(|s| s.id).collect();
        assert_eq!(ids, places.map(u64::from));
        let types: Vec<FrameType> = samples.iter().map(|s| s.frame_type).collect();
        assert_eq!(types, [Idr, P, B, P, B, P, B, P]);
        assert_eq!(fake.lsbs, places.map(|p| p * 2));
        assert_eq!(fake.ref_idcs, [3, 2, 0, 2, 0, 2, 0, 2]);
        // B picture 1 predicts from POCs 0 and 4; P picture 4 from 4.
        assert_eq!((fake.pictures[2].2, fake.pictures[2].3), (Some(0), Some(4)));
        assert_eq!((fake.pictures[3].2, fake.pictures[3].3), (Some(4), None));
        for s in &samples {
            assert_eq!(s.is_depended_on, s.frame_type != B);
        }
        let dts: Vec<i64> = samples.iter().map(|s| s.dts).collect();
        assert_eq!(dts, (-1..7).map(|n| n * 3000).collect::<Vec<_>>());
        assert!(samples.iter().all(|s| s.dts <= s.pts));
        let record = samples[0].configuration.clone().unwrap_or_default();
        let sps = crate::codec::h264::avcc::DecoderConfiguration::parse(&record)
            .ok()
            .and_then(|avcc| avcc.sequence_parameter_sets.first().copied())
            .and_then(|unit| crate::codec::h264::sps::Sps::parse(unit).ok())
            .ok_or_else(|| Unsupported("the record's SPS".into()))?;
        assert_eq!(sps.max_num_reorder_frames(), 1);
        assert_eq!(sps.max_num_ref_frames, 2);
        Ok(())
    }

    /// [`h264_frames_in_coding_order_keep_their_places`] for HEVC, whose
    /// order counts are the places themselves, and which codes no B slices
    /// ([`Profile::has_b_slices`]): a frame sent after a later one is a P
    /// picture nothing predicts from, predicting from the last reference.
    #[test]
    fn hevc_frames_in_coding_order_keep_their_places() -> Result<(), Unsupported> {
        use FrameType::{Idr, P};
        let places = [0, 2, 1, 4, 3, 5];
        let (samples, fake) = in_coding_order(
            EncoderSettings::new(Profile::HevcMain, 640, 360),
            &places,
            &[],
        )?;
        let types: Vec<FrameType> = samples.iter().map(|s| s.frame_type).collect();
        assert_eq!(types, [Idr, P, P, P, P, P]);
        let depended: Vec<bool> = samples.iter().map(|s| s.is_depended_on).collect();
        assert_eq!(depended, [true, true, false, true, false, true]);
        assert_eq!(fake.lsbs, places);
        assert_eq!((fake.pictures[2].2, fake.pictures[2].3), (Some(2), None));
        assert_eq!((fake.pictures[4].2, fake.pictures[4].3), (Some(4), None));
        let record = samples[0].configuration.clone().unwrap_or_default();
        let sps = crate::codec::hevc::hvcc::DecoderConfiguration::parse(&record)
            .ok()
            .and_then(|hvcc| {
                (hvcc.nal_units.into_iter())
                    .find(|unit| unit.first().map(|b| (b >> 1) & 0x3f) == Some(33))
            })
            .and_then(|unit| crate::codec::hevc::sps::Sps::parse(unit).ok())
            .ok_or_else(|| Unsupported("the record's SPS".into()))?;
        assert_eq!(sps.highest_ordering().max_num_reorder_pics, 1);
        Ok(())
    }

    /// In coding order, a profile or driver without B slices codes a frame
    /// sent after a later one as a P picture nothing predicts from, from the
    /// last reference; frames that keep display order are all references; a
    /// key frame where one is forced, or at a place not past its key
    /// frame's or the last reference's, starts again from the frame's place.
    #[test]
    fn frames_in_coding_order_without_b_slices_and_key_frames() -> Result<(), Unsupported> {
        use FrameType::{Idr, P};
        let settings = EncoderSettings::new(Profile::H264ConstrainedBaseline, 640, 360);
        let (samples, fake) = in_coding_order(settings, &[0, 2, 1, 3, 4, 4, 3, 6, 5], &[4])?;
        let types: Vec<FrameType> = samples.iter().map(|s| s.frame_type).collect();
        // Frame 4 is forced; the next, at its place, and the one after, at
        // one before it, are key frames too.
        assert_eq!(types, [Idr, P, P, P, Idr, Idr, Idr, P, P]);
        assert_eq!(fake.ref_idcs, [3, 2, 0, 2, 3, 3, 3, 2, 0]);
        assert_eq!(fake.lsbs, [0, 4, 2, 6, 0, 0, 0, 6, 4]);
        // The P picture at place 1 predicts from place 2's.
        assert_eq!(fake.pictures[2].2, Some(4));
        Ok(())
    }

    /// A frame in coding order is coded again in place of the last one as
    /// in display order, at its place, its DTS the last try's; a frame whose
    /// PTS is not a whole number of its durations has no place and is not
    /// taken.
    #[test]
    fn frames_in_coding_order_are_coded_again_in_place() -> Result<(), Unsupported> {
        let mut settings = in_place_settings(Profile::HevcMain);
        settings.coding_order = true;
        let mut encoder = Encoder::new(Fake::default(), settings, &limits())?;
        let mut coded = Vec::new();
        for place in [0, 2] {
            coded.extend(encoder.encode(&frame(place, false))?);
        }
        coded.extend(encoder.encode_in_place(&frame(2, false))?);
        coded.extend(encoder.encode(&frame(1, false))?);
        let mut odd = frame(3, false);
        odd.pts += 1;
        assert!(encoder.encode(&odd).is_err());
        coded.extend(encoder.flush());
        let Encoder { accelerator, .. } = encoder;
        let samples = samples(coded)?;
        let dts: Vec<i64> = samples.iter().map(|s| s.dts).collect();
        assert_eq!(dts, [-3000, 0, 0, 3000]);
        let types: Vec<FrameType> = samples.iter().map(|s| s.frame_type).collect();
        assert_eq!(
            types,
            [FrameType::Idr, FrameType::P, FrameType::P, FrameType::P]
        );
        // The kept pictures: the IDR picture, the second try at place 2,
        // and the picture at place 1, which predicts from it.
        assert_eq!(accelerator.lsbs, [0, 2, 1]);
        assert_eq!(accelerator.pictures[2].2, Some(2));
        assert!(!samples[3].is_depended_on);
        Ok(())
    }

    /// Frames the caller makes disposable, every other one, the QP changed
    /// with each as a guest's low-latency encoder changes it: P pictures of
    /// `nal_ref_idc` 0, whose `frame_num` the next reference takes again,
    /// each picture predicting from the last reference. A key frame among
    /// them is a reference, and a disposable frame coded again in its place
    /// stays one no other predicts from.
    #[test]
    fn a_disposable_picture_leaves_the_last_reference_the_last() -> Result<(), Unsupported> {
        use FrameType::{Idr, P};
        for profile in [
            Profile::H264ConstrainedBaseline,
            Profile::H264Main,
            Profile::H264High,
        ] {
            let mut encoder = Encoder::new(Fake::default(), in_place_settings(profile), &limits())?;
            let mut coded = Vec::new();
            for n in 0..8 {
                let disposable = n % 2 == 1;
                encoder.set_disposable(disposable);
                encoder.set_rate_control(at_qp(if disposable { 33 } else { 30 }))?;
                coded.extend(encoder.encode(&frame(n, n == 5))?);
                if n == 3 {
                    coded.extend(encoder.encode_in_place(&frame(n, false))?);
                }
            }
            coded.extend(encoder.flush());
            let Encoder { accelerator, .. } = encoder;
            let samples = samples(coded)?;
            let ids: Vec<u64> = samples.iter().map(|s| s.id).collect();
            assert_eq!(ids, [0, 1, 2, 3, 3, 4, 5, 6, 7]);
            assert!(samples.iter().all(|s| s.dts == s.pts));
            let depended: Vec<bool> = samples.iter().map(|s| s.is_depended_on).collect();
            assert_eq!(
                depended,
                [true, false, true, false, false, true, true, true, false]
            );
            // The kept pictures: one a frame.
            let types: Vec<FrameType> = accelerator.pictures.iter().map(|p| p.0).collect();
            assert_eq!(types, [Idr, P, P, P, P, Idr, P, P]);
            assert_eq!(accelerator.ref_idcs, [3, 0, 2, 0, 2, 3, 2, 0]);
            assert_eq!(accelerator.frame_nums, [0, 1, 1, 2, 2, 0, 1, 2]);
            assert_eq!(accelerator.lsbs, [0, 2, 4, 6, 8, 0, 2, 4]);
            assert_eq!(accelerator.qps, [30, 33, 30, 33, 30, 33, 30, 33]);
            // Each P picture's reference, by its order count.
            let list0: Vec<Option<i32>> = accelerator.pictures.iter().map(|p| p.2).collect();
            assert_eq!(
                list0,
                [
                    None,
                    Some(0),
                    Some(0),
                    Some(4),
                    Some(4),
                    None,
                    Some(0),
                    Some(2)
                ]
            );
        }
        Ok(())
    }

    #[test]
    fn hevc_predicts_from_the_last_picture_in_order() -> Result<(), Unsupported> {
        let mut settings = EncoderSettings::new(Profile::HevcMain10, 100, 50);
        settings.key_frame_interval = Some(4);
        let mut encoder = Encoder::new(Fake::default(), settings.clone(), &limits())?;
        // Below the driver's smallest surface: coded at 128x128, cropped.
        assert_eq!(encoder.coded_size(), (128, 128));
        assert_eq!(encoder.b_frames(), 0);
        drop(encoder.encode(&frame(0, false))?);
        let (samples, fake) = run(settings, 6)?;
        let order: Vec<u64> = samples.iter().map(|s| s.id).collect();
        assert_eq!(order, [0, 1, 2, 3, 4, 5]);
        assert!(samples.iter().all(|s| s.dts == s.pts));
        assert_eq!(fake.pictures[1].2, Some(0));
        assert_eq!(fake.pictures[3].2, Some(2));
        assert_eq!(fake.pictures[4].0, FrameType::Idr);
        assert_eq!(fake.pictures[5].2, Some(0));
        Ok(())
    }

    /// Where the driver takes no HEVC slice with references in one list
    /// alone, a P picture's is a B slice that names its one reference in
    /// both, as a decoder reads it. H.264's P pictures stay as they are.
    #[test]
    fn a_p_picture_names_its_reference_in_both_lists_where_the_driver_asks_it()
    -> Result<(), Unsupported> {
        use crate::codec::hevc::{place::tests::read, slice::SliceType};
        let limits = DriverLimits {
            both_lists: true,
            ..limits()
        };
        for (profile, list1) in [(Profile::HevcMain, Some(0)), (Profile::H264Main, None)] {
            let mut settings = EncoderSettings::new(profile, 640, 360);
            settings.allow_frame_reordering = false;
            let mut encoder = Encoder::new(Fake::default(), settings, &limits)?;
            let mut coded = encoder.encode(&frame(0, false))?;
            coded.extend(encoder.encode(&frame(1, false))?);
            coded.extend(encoder.flush());
            let samples = samples(coded)?;
            assert_eq!(samples[1].frame_type, FrameType::P);
            let (_, _, first, second, ..) = encoder.accelerator.pictures[1];
            assert_eq!((first, second), (Some(0), list1), "{profile:?}");
            if list1.is_some() {
                let header = read(&encoder.configuration(), &samples[1].data[4..]);
                assert_eq!(header.slice_type, SliceType::B);
                assert_eq!(header.short_term_rps.negative(), [(-1, true)]);
                let most = (
                    header.num_ref_idx_l0_active_minus1,
                    header.num_ref_idx_l1_active_minus1,
                );
                assert_eq!((header.num_pic_total_curr, most), (1, (0, 0)));
            }
        }
        Ok(())
    }

    #[test]
    fn h264_order_counts_stay_within_32_bits() -> Result<(), Unsupported> {
        use FrameType::{B, Idr, P};
        let mut settings = EncoderSettings::new(Profile::H264High, 640, 360);
        settings.key_frame_interval = None;
        let mut encoder = Encoder::new(Fake::default(), settings, &limits())?;
        assert_eq!(encoder.b_frames(), 1);
        let mut coded = encoder.encode(&frame(0, false))?;
        encoder.planner.skip_to(MAX_ORDER - 2);
        for n in 1..6 {
            coded.extend(encoder.encode(&frame(n, false))?);
        }
        coded.extend(encoder.flush());
        let samples = samples(coded)?;
        let Encoder { accelerator, .. } = encoder;
        // Frame 3 has the highest order, and frame 4, which would pass it,
        // is an IDR picture: I0 B1 P2 P3 I4 P5 in display order.
        let order: Vec<u64> = samples.iter().map(|s| s.id).collect();
        assert_eq!(order, [0, 2, 1, 3, 4, 5]);
        let types: Vec<FrameType> = samples.iter().map(|s| s.frame_type).collect();
        assert_eq!(types, [Idr, P, B, P, Idr, P]);
        let pocs: Vec<i32> = accelerator.pictures.iter().map(|p| p.1).collect();
        let top = i32::MAX - 1;
        assert_eq!(pocs, [0, top - 2, top - 4, top, 0, 2]);
        assert_eq!(accelerator.lsbs, [0, 252, 250, 254, 0, 2]);
        Ok(())
    }

    #[test]
    fn hevc_order_counts_end_where_h264s_do() -> Result<(), Unsupported> {
        use FrameType::{Idr, P};
        let mut settings = EncoderSettings::new(Profile::HevcMain, 640, 360);
        settings.key_frame_interval = None;
        let mut encoder = Encoder::new(Fake::default(), settings, &limits())?;
        let mut coded = encoder.encode(&frame(0, false))?;
        encoder.planner.skip_to(MAX_ORDER - 1);
        for n in 1..5 {
            coded.extend(encoder.encode(&frame(n, false))?);
        }
        // The last picture is the accelerator's once the stream is flushed.
        coded.extend(encoder.flush());
        let samples = samples(coded)?;
        let Encoder { accelerator, .. } = encoder;
        let types: Vec<FrameType> = samples.iter().map(|s| s.frame_type).collect();
        assert_eq!(types, [Idr, P, P, Idr, P]);
        let pocs: Vec<i32> = accelerator.pictures.iter().map(|p| p.1).collect();
        let top = i32::try_from(MAX_ORDER).unwrap_or(0);
        assert_eq!(pocs, [0, top - 1, top, 0, 1]);
        assert_eq!(accelerator.lsbs, [0, 254, 255, 0, 1]);
        // The picture after the IDR picture predicts from it.
        assert_eq!(accelerator.pictures[4].2, Some(0));
        Ok(())
    }

    #[test]
    fn what_the_driver_lacks_is_refused() {
        let mut settings = EncoderSettings::new(Profile::H264Main, 1920, 1080);
        settings.rate_control = RateControl::QualityVariableBitRate {
            average_bits_per_second: 1_000_000,
            peak_bits_per_second: 2_000_000,
            quality: 25,
        };
        assert!(Encoder::new(Fake::default(), settings, &limits()).is_err());
        let settings = EncoderSettings::new(Profile::H264Main, 1921, 1080);
        assert!(Encoder::new(Fake::default(), settings, &limits()).is_err());
    }

    #[test]
    fn frame_delay_and_reordering_bound_b_pictures() -> Result<(), Unsupported> {
        let mut settings = EncoderSettings::new(Profile::H264Main, 640, 360);
        settings.max_frame_delay = Some(2);
        assert_eq!(
            Encoder::new(Fake::default(), settings.clone(), &limits())?.b_frames(),
            1
        );
        settings.max_frame_delay = Some(0);
        assert_eq!(
            Encoder::new(Fake::default(), settings.clone(), &limits())?.b_frames(),
            0
        );
        settings.max_frame_delay = None;
        settings.allow_frame_reordering = false;
        assert_eq!(
            Encoder::new(Fake::default(), settings.clone(), &limits())?.b_frames(),
            0
        );
        settings.allow_frame_reordering = true;
        settings.profile = Profile::H264ConstrainedBaseline;
        assert_eq!(
            Encoder::new(Fake::default(), settings, &limits())?.b_frames(),
            0
        );
        Ok(())
    }

    #[test]
    fn rate_control_changes_go_with_the_next_picture() -> Result<(), Unsupported> {
        let settings = EncoderSettings::new(Profile::H264Main, 640, 360);
        let mut encoder = Encoder::new(Fake::default(), settings, &limits())?;
        drop(encoder.encode(&frame(0, false))?);
        assert!(
            encoder
                .set_rate_control(RateControl::ConstantQp {
                    intra: 20,
                    predicted: 22,
                    bidirectional: 24,
                })
                .is_err()
        );
        encoder.set_rate_control(RateControl::VariableBitRate {
            average_bits_per_second: 2_000_000,
            peak_bits_per_second: 3_000_000,
        })?;
        for n in 1..4 {
            drop(encoder.encode(&frame(n, false))?);
        }
        let changed: Vec<bool> = encoder.accelerator().pictures.iter().map(|p| p.5).collect();
        assert_eq!(changed, [true, true, false]);
        assert!(
            encoder.encode(&frame(2, false)).is_err(),
            "a PTS going back"
        );
        Ok(())
    }

    /// A picture's bytes in the hard limit's tests: key frames 400,000 at
    /// QP 26 and P pictures 1,000, each 6 QP halving them.
    fn costly_key_frames(frame_type: FrameType, qp: u8) -> usize {
        let at_26 = if frame_type == FrameType::Idr {
            400_000.0
        } else {
            1_000.0
        };
        (at_26 * ((26.0 - f64::from(qp)) / 6.0).exp2()) as usize
    }

    /// Settings held to a limit of 450 kbit/s: a peak of 300 kbit/s, and
    /// half a second's buffer at it.
    fn limited() -> EncoderSettings {
        let mut settings = EncoderSettings::new(Profile::H264Main, 640, 360);
        settings.rate_control = RateControl::VariableBitRate {
            average_bits_per_second: 300_000,
            peak_bits_per_second: 300_000,
        };
        settings.buffer_milliseconds = 500;
        settings.hard_limit = true;
        settings.key_frame_interval = Some(30);
        settings.allow_frame_reordering = false;
        settings
    }

    /// `frames` frames of 30 a second through a fake whose pictures cost
    /// [`costly_key_frames`].
    fn run_costly(
        settings: EncoderSettings,
        limits: &DriverLimits,
        frames: u32,
    ) -> Result<(Vec<EncodedSample>, Fake), Unsupported> {
        let fake = Fake {
            sizes: Some(costly_key_frames),
            ..Fake::default()
        };
        let mut encoder = Encoder::new(fake, settings, limits)?;
        let mut coded = Vec::new();
        for n in 0..frames {
            coded.extend(encoder.encode(&frame(n, false))?);
        }
        coded.extend(encoder.flush());
        let Encoder { accelerator, .. } = encoder;
        Ok((samples(coded)?, accelerator))
    }

    #[test]
    fn a_hard_limit_codes_a_picture_again_until_it_fits() -> Result<(), Unsupported> {
        let (samples, fake) = run_costly(limited(), &limits(), 90)?;
        assert!(fake.picture_qp);
        assert_eq!(samples.len(), 90);
        assert_eq!(fake.pictures.len(), 90);
        // The first key frame, 3.2 Mbit at QP 26, does not fit the
        // 450 kbit second at the QP planned for it before any was coded.
        assert!(fake.calls > 90, "{} calls", fake.calls);
        assert!(fake.qps[0] > 26);
        // No second holds more than the buffer and a second at the peak.
        let bits: Vec<usize> = samples.iter().map(|s| s.data.len() * 8).collect();
        let busiest = bits
            .windows(30)
            .map(|w| w.iter().sum::<usize>())
            .max()
            .unwrap_or(0);
        assert!(busiest <= 450_000, "{busiest}");
        // A picture coded again keeps its place: the next predicts from it.
        assert_eq!(fake.pictures[1].2, Some(0));
        assert!(samples.iter().enumerate().all(|(n, s)| s.id == n as u64));
        Ok(())
    }

    #[test]
    fn a_stream_with_no_hard_limit_keeps_the_drivers_rate_control() -> Result<(), Unsupported> {
        let mut unlimited = limited();
        unlimited.hard_limit = false;
        let (_, fake) = run_costly(unlimited, &limits(), 30)?;
        assert!(!fake.picture_qp);
        assert_eq!(fake.calls, 30);
        assert!(fake.qps.iter().all(|&qp| qp == PPS_QP));
        Ok(())
    }

    /// HEVC or H.264 at constant QPs with no B pictures, as the guest's
    /// paravirtual encoders ask (each picture's QP its own).
    fn in_place_settings(profile: Profile) -> EncoderSettings {
        let mut settings = EncoderSettings::new(profile, 640, 360);
        settings.rate_control = at_qp(30);
        settings.key_frame_interval = Some(30);
        settings.allow_frame_reordering = false;
        settings
    }

    fn at_qp(qp: u8) -> RateControl {
        RateControl::ConstantQp {
            intra: qp,
            predicted: qp,
            bidirectional: qp,
        }
    }

    /// What `frames` frames, each `(n, key, again)`, come out as through an
    /// encoder of `settings`: frame `n` (a key frame where `key`), coded at
    /// QP 30, then coded in place of itself at QP 33, 36 and so on as many
    /// times as `again` says, each QP set as it changes. Each result, with
    /// the fake once flushed.
    fn coded_again(
        settings: EncoderSettings,
        frames: &[(u32, bool, u8)],
    ) -> Result<(Vec<Coded<Unsupported>>, Fake), Unsupported> {
        let mut encoder = Encoder::new(Fake::default(), settings, &limits())?;
        let mut coded = Vec::new();
        let mut qp = 30;
        let mut set = |encoder: &mut Encoder<Fake>, to: u8| {
            let changed = qp != to;
            qp = to;
            if changed {
                encoder.set_rate_control(at_qp(to))
            } else {
                Ok(())
            }
        };
        for &(n, key, again) in frames {
            set(&mut encoder, 30)?;
            coded.extend(encoder.encode(&frame(n, key))?);
            for retry in 1..=again {
                set(&mut encoder, 30 + 3 * retry)?;
                coded.extend(encoder.encode_in_place(&frame(n, key))?);
            }
        }
        coded.extend(encoder.flush());
        let Encoder { accelerator, .. } = encoder;
        Ok((coded, accelerator))
    }

    /// A picture as the fake saw it (`Seen`), without whether rate control
    /// went with it.
    type Placed = (FrameType, i32, Option<i32>, Option<i32>, Vec<u64>);

    /// Each picture the fake kept, without whether rate control went with it.
    fn placed(fake: &Fake) -> Vec<Placed> {
        (fake.pictures.iter())
            .map(|p| (p.0, p.1, p.2, p.3, p.4.clone()))
            .collect()
    }

    /// The frames' samples, last try of each, and the fake.
    fn last_tries(
        settings: EncoderSettings,
        frames: &[(u32, bool, u8)],
    ) -> Result<(Vec<EncodedSample>, Vec<EncodedSample>, Fake), Unsupported> {
        let (coded, fake) = coded_again(settings, frames)?;
        let all = samples(coded)?;
        let mut last: Vec<EncodedSample> = Vec::new();
        for sample in &all {
            match last.last_mut() {
                Some(previous) if previous.id == sample.id => *previous = sample.clone(),
                _ => last.push(sample.clone()),
            }
        }
        Ok((all, last, fake))
    }

    #[test]
    fn a_picture_coded_in_place_is_the_one_it_replaces_at_another_qp() -> Result<(), Unsupported> {
        use FrameType::{Idr, P};
        for profile in [Profile::HevcMain, Profile::HevcMain10, Profile::H264Main] {
            let settings = in_place_settings(profile);
            let plain: Vec<_> = (0..5).map(|n| (n, false, 0)).collect();
            let (_, once, plain_fake) = last_tries(settings.clone(), &plain)?;
            // Frame 2 coded again once in its place, at QP 33.
            let again: Vec<_> = (0..5).map(|n| (n, false, u8::from(n == 2))).collect();
            let (all, last, fake) = last_tries(settings, &again)?;
            assert_eq!(all.len(), 6, "{profile:?}");
            assert_eq!(fake.calls, 6, "{profile:?}");
            // The stream is the one without it but for the QP of picture 2,
            // and the rate control sent with the QPs that changed: the same
            // types, order counts, references and frame numbers, and the
            // picture after it predicts from it.
            assert_eq!(placed(&fake), placed(&plain_fake), "{profile:?}");
            assert_eq!(fake.lsbs, plain_fake.lsbs, "{profile:?}");
            assert_eq!(fake.qps, [30, 30, 33, 30, 30], "{profile:?}");
            let sent: Vec<bool> = fake.pictures.iter().map(|p| p.5).collect();
            assert_eq!(sent, [true, false, true, true, false], "{profile:?}");
            assert_eq!(fake.pictures[3].2, Some(fake.pictures[2].1), "{profile:?}");
            let types: Vec<FrameType> = last.iter().map(|s| s.frame_type).collect();
            assert_eq!(types, [Idr, P, P, P, P], "{profile:?}");
            // Each try of frame 2 has its time stamps.
            let tries: Vec<(u64, i64, i64)> = (all.iter())
                .filter(|s| s.id == 2)
                .map(|s| (s.id, s.pts, s.dts))
                .collect();
            assert_eq!(tries, [(2, 6000, 6000), (2, 6000, 6000)], "{profile:?}");
            let times = |samples: &[EncodedSample]| -> Vec<(i64, i64)> {
                samples.iter().map(|s| (s.pts, s.dts)).collect()
            };
            assert_eq!(times(&last), times(&once), "{profile:?}");
        }
        Ok(())
    }

    #[test]
    fn a_picture_coded_in_place_twice_in_a_row_keeps_its_place() -> Result<(), Unsupported> {
        let settings = in_place_settings(Profile::HevcMain);
        let plain: Vec<_> = (0..4).map(|n| (n, false, 0)).collect();
        let (_, _, plain_fake) = last_tries(settings.clone(), &plain)?;
        let again: Vec<_> = (0..4)
            .map(|n| (n, false, if n == 1 { 2 } else { 0 }))
            .collect();
        let (all, last, fake) = last_tries(settings, &again)?;
        let ids: Vec<u64> = all.iter().map(|s| s.id).collect();
        assert_eq!(ids, [0, 1, 1, 1, 2, 3]);
        assert_eq!(fake.calls, 6);
        assert_eq!(placed(&fake), placed(&plain_fake));
        assert_eq!(fake.qps, [30, 36, 30, 30]);
        assert_eq!(last.len(), 4);
        Ok(())
    }

    #[test]
    fn a_picture_after_an_idr_picture_or_one_coded_in_place_of_it() -> Result<(), Unsupported> {
        use FrameType::{Idr, P};
        let settings = in_place_settings(Profile::HevcMain);
        // The IDR picture coded again in its place: an IDR picture, which
        // carries the configuration record again, and the P picture after
        // it predicts from it.
        let (all, _, fake) = last_tries(settings.clone(), &[(0, true, 1), (1, false, 0)])?;
        let types: Vec<FrameType> = all.iter().map(|s| s.frame_type).collect();
        assert_eq!(types, [Idr, Idr, P]);
        assert!(all[0].configuration.is_some() && all[1].configuration.is_some());
        assert_eq!(all[1].configuration, all[0].configuration);
        assert!(all[2].configuration.is_none());
        assert_eq!(fake.qps, [33, 30]);
        assert_eq!(fake.pictures[1].2, Some(0));
        // The P picture right after the IDR picture coded again: it still
        // predicts from the IDR picture.
        let (all, _, fake) = last_tries(settings, &[(0, true, 0), (1, false, 1), (2, false, 0)])?;
        let types: Vec<FrameType> = all.iter().map(|s| s.frame_type).collect();
        assert_eq!(types, [Idr, P, P, P]);
        assert_eq!(fake.qps, [30, 33, 30]);
        assert_eq!(fake.pictures[1].1, 1);
        assert_eq!(fake.pictures[1].2, Some(0));
        assert_eq!(fake.pictures[2].2, Some(1));
        // All key frames: each coded again in its place is an IDR picture
        // again, at its own place.
        let keys: Vec<_> = (0..4).map(|n| (n, true, 1)).collect();
        let (all, last, fake) = last_tries(in_place_settings(Profile::HevcMain), &keys)?;
        assert_eq!(all.len(), 8);
        assert!(last.iter().all(|s| s.frame_type == Idr));
        assert_eq!(fake.pictures.len(), 4);
        assert_eq!(fake.qps, [33, 33, 33, 33]);
        Ok(())
    }

    #[test]
    fn a_frame_not_coded_in_place_starts_the_stream_again() -> Result<(), Unsupported> {
        use FrameType::{Idr, P};
        let refused = |encoder: &mut Encoder<Fake>, frame: &InputFrame<'_>| {
            encoder.encode_in_place(frame).is_err()
        };
        // None coded yet; another PTS than the last frame's; a key frame in
        // place of a P picture. Each is refused, and the frame after it is
        // coded as an IDR picture.
        let mut encoder = Encoder::new(
            Fake::default(),
            in_place_settings(Profile::HevcMain),
            &limits(),
        )?;
        assert!(refused(&mut encoder, &frame(0, false)));
        let mut coded = encoder.encode(&frame(0, false))?;
        coded.extend(encoder.encode(&frame(1, false))?);
        assert!(refused(&mut encoder, &frame(2, false)));
        coded.extend(encoder.encode(&frame(2, false))?);
        coded.extend(encoder.encode(&frame(3, false))?);
        assert!(refused(&mut encoder, &frame(3, true)));
        coded.extend(encoder.encode(&frame(4, false))?);
        // Refused twice in a row: nothing is held after the first.
        assert!(refused(&mut encoder, &frame(5, false)));
        assert!(refused(&mut encoder, &frame(4, false)));
        coded.extend(encoder.encode(&frame(5, false))?);
        let types: Vec<FrameType> = samples(coded)?.iter().map(|s| s.frame_type).collect();
        assert_eq!(types, [Idr, P, Idr, P, Idr, Idr]);
        // After a picture that failed.
        let fake = Fake {
            fail_call: Some(1),
            ..Fake::default()
        };
        let mut encoder = Encoder::new(fake, in_place_settings(Profile::HevcMain), &limits())?;
        drop(encoder.encode(&frame(0, false))?);
        assert!(encoder.encode(&frame(1, false))?[0].is_err());
        assert!(refused(&mut encoder, &frame(1, false)));
        // With B pictures, and held to a hard limit: never.
        let mut settings = in_place_settings(Profile::H264High);
        settings.allow_frame_reordering = true;
        let mut encoder = Encoder::new(Fake::default(), settings, &limits())?;
        assert_eq!(encoder.b_frames(), 1);
        for n in 0..4 {
            drop(encoder.encode(&frame(n, false))?);
        }
        assert!(refused(&mut encoder, &frame(3, false)));
        let mut encoder = Encoder::new(Fake::default(), limited(), &limits())?;
        drop(encoder.encode(&frame(0, false))?);
        assert!(refused(&mut encoder, &frame(0, false)));
        Ok(())
    }
}
