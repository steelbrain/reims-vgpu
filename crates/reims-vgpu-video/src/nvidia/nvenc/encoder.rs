//! An NVENC encode session: raw 4:2:0 frames in, H.264 or HEVC access
//! units out, in decode order.
//!
//! NVENC decides each picture's type (`enablePTD`), writes its own
//! parameter sets and slice headers, and keeps its own references; this
//! module configures it from a preset, copies each frame into an input
//! buffer of NVENC's, or has NVENC read it where another API's GPU wrote
//! it, in memory CUDA imported ([`NvencEncoder::encode_device`]), and reads
//! each access unit back. A key frame is
//! forced where the caller asks for one; NVENC places the rest by its GOP
//! length. B pictures are never references here, so a reference is encoded
//! at most one frame ahead of its display order.
//!
//! A session in coding order ([`EncodeParams::coding_order`]) takes frames
//! in the order an encoder above it codes them, each at its place in
//! display order, and plans each picture itself, as the codec crate's
//! encoder does (`gop`'s `CodingOrder`): NVENC's picture type decision is
//! off, and each picture goes with its type, whether it is a reference and
//! its order count in display order.
//!
//! An interactive session ([`NvencEncoder::new_interactive`]) is H.264 in
//! display order with no B pictures, whose pictures this module plans too,
//! NVENC's picture type decision off: the first frame and each forced key
//! frame is an IDR picture, and each other frame a P picture, a reference
//! unless the caller made the frames disposable
//! ([`NvencEncoder::set_disposable`]), where it is a P picture no other
//! predicts from, sent as `NV_ENC_PIC_TYPE_P` with `refPicFlag` 0 and coded
//! from the last reference, which stays the reference. This module passes
//! twice the picture's place since the last IDR picture as its order count
//! (`displayPOCSyntax`), but NVENC takes no POC type (`NV_ENC_CONFIG_H264`
//! has no field for one; **read**) and writes type 2, whose order counts
//! follow `frame_num` (**measured** 2026-12-16 on Linux, NVIDIA 620.85.02:
//! an RTX 2080 on Baseline, Main and High, potluck m3-max-103938, and an
//! RTX 3090 on Baseline, m3-max-104026). A disposable picture does not
//! advance `frame_num`, so two in a row would share an order count, which
//! H.264 forbids at POC type 2 (Rec. ITU-T H.264 (V16) (06/2026),
//! 7.4.2.1.1; **cited**). The guest never sends two in a row: its driver
//! marks a frame disposable where AppleGVA's own NAL record gives
//! `nal_ref_idc` 0, one frame at a time
//! (`guest/bundle/src/RgfxVideoDriver.cpp`; **read**), and Apple's encoder
//! writes no two such access units in a row (**measured** on an M3 Max,
//! macOS 27.0.1, potluck m3-max-104044: Baseline, Main and High with a base
//! layer at half the frame rate; it codes no frame with one at a quarter or
//! a third).
//!
//! A session made to code frames in place ([`NvencEncoder::new_in_place`])
//! codes each frame without advancing NVENC's state, which a state buffer
//! keeps as it is after the frame, and advances it to that state
//! (`nvEncRestoreEncoderState`) only as the next frame comes, or the stream
//! ends ([`NvencEncoder::keep`]). Until then the frame can be coded again in
//! its place ([`NvencEncoder::encode_in_place`]), from NVENC's state before
//! it: the same place in the stream, at the rate control's settings then.

use std::collections::VecDeque;
use std::sync::Arc;

use super::ffi::{self, GUID, Zeroed};
use super::{Buffer, PicturePlan, Session, Submission};
use crate::codec::encode::gop::CodingOrder;
use crate::codec::encode::{Codec, FrameRate, FrameType, Profile, RateControl};
use crate::nvidia::cuda::Gpu;
use crate::nvidia::error::Error;
use crate::nvidia::external::ImportedBuffer;

/// NVENC's GUID of `codec`.
fn codec_guid(codec: Codec) -> GUID {
    match codec {
        Codec::H264 => ffi::NV_ENC_CODEC_H264_GUID,
        Codec::Hevc => ffi::NV_ENC_CODEC_HEVC_GUID,
    }
}

/// NVENC's GUID of `profile`; none of HEVC Main 4:2:2 10, which this module
/// does not ask it to encode.
fn profile_guid(profile: Profile) -> Option<GUID> {
    Some(match profile {
        Profile::H264ConstrainedBaseline => ffi::NV_ENC_H264_PROFILE_BASELINE_GUID,
        Profile::H264Main => ffi::NV_ENC_H264_PROFILE_MAIN_GUID,
        Profile::H264High => ffi::NV_ENC_H264_PROFILE_HIGH_GUID,
        Profile::HevcMain => ffi::NV_ENC_HEVC_PROFILE_MAIN_GUID,
        Profile::HevcMain10 => ffi::NV_ENC_HEVC_PROFILE_MAIN10_GUID,
        Profile::HevcMain42210 => return None,
    })
}

/// Whether NVENC codes B pictures of `profile`: of HEVC's too, whose slices
/// the VA-API backend's encoder codes without them
/// ([`Profile::has_b_slices`]).
fn has_b_pictures(profile: Profile) -> bool {
    profile != Profile::H264ConstrainedBaseline
}

/// The format of an input frame of `profile`.
fn buffer_format(profile: Profile) -> ffi::NV_ENC_BUFFER_FORMAT {
    if profile.bit_depth() > 8 {
        ffi::NV_ENC_BUFFER_FORMAT_YUV420_10BIT
    } else {
        ffi::NV_ENC_BUFFER_FORMAT_NV12
    }
}

/// NVENC's preset tuning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tuning {
    /// For files and streams that may be buffered.
    HighQuality,
    /// For live streams: no B pictures by default.
    LowLatency,
}

/// What an encode session is made with.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodeParams {
    /// The profile, and so the codec and bit depth.
    pub profile: Profile,
    /// The picture's width.
    pub width: u32,
    /// The picture's height.
    pub height: u32,
    /// Frames a second.
    pub frame_rate: FrameRate,
    /// The rate control: a QVBR is NVENC's VBR at its target quality.
    pub rate_control: RateControl,
    /// How long the VBV buffer holds at the peak rate, in milliseconds.
    pub buffer_milliseconds: u32,
    /// The frames from one IDR picture to the next; none for NVENC never
    /// placing one of its own.
    pub gop_length: Option<u32>,
    /// The B pictures between references; 0 for none.
    pub b_frames: u32,
    /// Whether frames come in the order they are coded, each at its place
    /// in display order, its index (module doc): with no B pictures of
    /// NVENC's own (`b_frames` 0), a frame sent after a later one is a B
    /// picture where the profile and NVENC have them, else a P picture
    /// nothing predicts from.
    pub coding_order: bool,
    /// The level as the bitstream numbers it, or none for NVENC's choice.
    pub level: Option<u32>,
    /// H.264's entropy coder: true for CABAC, false for CAVLC, none for the
    /// profile's default.
    pub cabac: Option<bool>,
    /// The VUI's `video_full_range_flag`.
    pub full_range: bool,
    /// The VUI's colour code points (H.273): primaries, transfer, matrix.
    pub colour: Option<(u8, u8, u8)>,
    /// The display aspect ratio NVENC derives the sample aspect ratio from;
    /// none for square samples.
    pub display_aspect: Option<(u32, u32)>,
    /// The preset, 1 (fastest) to 7 (best).
    pub preset: u8,
    /// The preset's tuning.
    pub tuning: Tuning,
}

/// A picture's type, as NVENC reports it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PictureType {
    /// An IDR picture.
    Idr,
    /// An I picture that is not IDR.
    Intra,
    /// A P picture, a reference.
    Predicted,
    /// A P picture nothing predicts from.
    NonReferencePredicted,
    /// A B picture (never a reference here).
    Bidirectional,
}

impl PictureType {
    fn from_raw(raw: ffi::NV_ENC_PIC_TYPE) -> Result<Self, Error> {
        Ok(match raw {
            ffi::NV_ENC_PIC_TYPE_IDR => Self::Idr,
            ffi::NV_ENC_PIC_TYPE_I => Self::Intra,
            ffi::NV_ENC_PIC_TYPE_P => Self::Predicted,
            ffi::NV_ENC_PIC_TYPE_NONREF_P => Self::NonReferencePredicted,
            ffi::NV_ENC_PIC_TYPE_B => Self::Bidirectional,
            other => {
                return Err(Error::Unsupported(format!(
                    "NVENC wrote a picture of type {other}"
                )));
            }
        })
    }

    /// Whether later pictures may predict from it.
    pub fn is_reference(self) -> bool {
        matches!(self, Self::Idr | Self::Intra | Self::Predicted)
    }
}

/// One pending bitstream's own result: its packet, or why it does not
/// read. A bitstream that does not read names no frame.
pub type Bitstream = Result<Packet, Error>;

/// One encoded access unit, in decode order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Packet {
    /// The access unit as NVENC writes it: Annex B, with parameter sets
    /// before each IDR picture.
    pub data: Vec<u8>,
    /// The index of the frame it encodes, as [`RawFrame::index`] gave it.
    pub index: u64,
    /// The picture's type.
    pub picture_type: PictureType,
    /// NVENC's average QP for the picture.
    pub average_qp: u32,
}

/// One raw frame: a luma plane and an interleaved chroma plane half as
/// tall, at the profile's bit depth (16-bit samples, high bits, for 10).
#[derive(Clone, Copy, Debug)]
pub struct RawFrame<'a> {
    /// The luma plane and its bytes per row.
    pub luma: (&'a [u8], usize),
    /// The chroma plane and its bytes per row.
    pub chroma: (&'a [u8], usize),
    /// The caller's index for the frame, given back with its packet; each
    /// later than the last, or in coding order its place in display order.
    pub index: u64,
    /// Whether it must be an IDR picture.
    pub force_idr: bool,
}

/// One raw frame in device memory another API's GPU wrote, imported on the
/// encoder's GPU ([`NvencEncoder::encode_device`]): its luma's rows from
/// the import's first byte, `pitch` apart, then its chroma's rows, half as
/// many (rounded up), at the same pitch, at the profile's bit depth.
#[derive(Clone, Copy, Debug)]
pub struct DeviceFrame<'a> {
    /// The memory the frame lies in.
    pub input: &'a Arc<ImportedBuffer>,
    /// Bytes from one row to the next: a multiple of 4, as NVENC takes it.
    pub pitch: u32,
    /// The caller's index for the frame, given back with its packet; each
    /// later than the last, or in coding order its place in display order.
    pub index: u64,
    /// Whether it must be an IDR picture.
    pub force_idr: bool,
}

/// An input buffer and a bitstream buffer of the session.
struct Slot {
    input: Buffer,
    output: Buffer,
}

/// Device memory registered with the session as input
/// ([`NvencEncoder::encode_device`]), at a pitch. The session holds it as
/// long as NVENC has it ([`Session::register_input`]), past this encoder
/// where a frame is late.
struct DeviceInput {
    import: Arc<ImportedBuffer>,
    pitch: u32,
    registered: Buffer,
}

/// Ours: the most device inputs a session registers. A caller writes its
/// frames into a few memories in turn.
const MOST_DEVICE_INPUTS: usize = 8;

/// An NVENC encoder.
pub struct NvencEncoder {
    params: EncodeParams,
    slots: Vec<Slot>,
    /// The slot the next frame goes in.
    next: usize,
    /// Slots submitted whose bitstreams are not read yet, oldest first.
    pending: VecDeque<usize>,
    /// The frames NVENC may hold before it writes one: the B pictures.
    held: u32,
    /// The frames submitted, which number them for NVENC (`frameIdx`).
    submitted: u32,
    /// The parameter sets, Annex B, as `nvEncGetSequenceParams` gives them.
    sequence_parameters: Vec<u8>,
    /// The registered input each slot's pending frame reads, if it is
    /// device memory.
    slot_inputs: Vec<Option<Buffer>>,
    /// The lock's `pictureType` of each access unit read, kept in tests to
    /// print what the driver answers.
    #[cfg(test)]
    lock_types: std::cell::RefCell<Vec<ffi::NV_ENC_PIC_TYPE>>,
    /// Whether each frame is coded without advancing NVENC's state (module
    /// doc).
    holds: bool,
    /// The last frame coded so, while NVENC's state is the one before it.
    unkept: Option<Unkept>,
    /// The next frame is coded as an IDR picture: NVENC's state is not the
    /// one after the last frame the caller has.
    restart: bool,
    /// The planner of a session in coding order (module doc).
    coding: Option<CodingOrder>,
    /// Guest-selected references, with no B pictures or lookahead.
    interactive: Option<Interactive>,
    session: Session,
    /// The device memory registered as input.
    device_inputs: Vec<DeviceInput>,
}

/// The last frame a session that codes frames in place coded (module doc):
/// what coding it again takes.
#[derive(Clone, Copy, Debug)]
struct Unkept {
    /// The caller's index for it.
    index: u64,
    /// Its `frameIdx`.
    frame_idx: u32,
    /// Whether it was asked to be an IDR picture.
    idr: bool,
    /// What NVENC coded it as.
    picture_type: PictureType,
    /// Its plan, in coding order.
    planned: Option<PicturePlan>,
}

/// NVENC's plan of a picture `planned` in coding order (module doc), of an
/// HEVC session where `hevc`: its type, and its order count in display
/// order, H.264's twice its order, as the codec crate's encoder counts it.
/// A P picture nothing predicts from is HEVC's NVENC non-reference P, and
/// H.264's a P picture that `refPicFlag` 0 keeps from being a reference:
/// given `NV_ENC_PIC_TYPE_NONREF_P`, an RTX 2080 (NVIDIA 620.85.02) wrote an
/// H.264 one as an IDR picture's slices (`nal_unit_type` 5) with
/// `nal_ref_idc` 0 and answered IDR in the lock (**measured** 2026-12-16,
/// potluck m3-max-103981 and m3-max-103989).
fn plan_of(planned: crate::codec::encode::gop::Planned<()>, hevc: bool) -> PicturePlan {
    let reference = planned.reference.is_some();
    PicturePlan {
        picture_type: match (planned.frame_type, reference) {
            (FrameType::Idr, _) => ffi::NV_ENC_PIC_TYPE_IDR,
            (FrameType::P, false) if hevc => ffi::NV_ENC_PIC_TYPE_NONREF_P,
            (FrameType::P, _) => ffi::NV_ENC_PIC_TYPE_P,
            (FrameType::B, _) => ffi::NV_ENC_PIC_TYPE_B,
        },
        reference,
        display_poc: if hevc {
            planned.order
        } else {
            planned.order.saturating_mul(2)
        },
        hevc,
    }
}

/// Ours: input and bitstream buffers beyond what NVENC holds, so that a
/// frame never waits for a buffer to come back.
const EXTRA_SLOTS: usize = 3;

#[derive(Default)]
struct Interactive {
    order: u32,
    disposable: bool,
}

impl Interactive {
    fn next(&mut self, key: bool) -> PicturePlan {
        let idr = key || self.order == 0;
        if idr {
            self.order = 0;
        }
        // NVENC reports NONREF_P on output. On input it takes P and a
        // cleared refPicFlag. Sending NONREF_P produced a malformed IDR
        // on the RTX 3070 (Windows, 621.01).
        let reference = idr || !self.disposable;
        let picture_type = if idr {
            ffi::NV_ENC_PIC_TYPE_IDR
        } else {
            ffi::NV_ENC_PIC_TYPE_P
        };
        let display_poc = self.order * 2;
        self.order = (self.order + 1) & 0x3fff_ffff;
        PicturePlan {
            hevc: false,
            picture_type,
            reference,
            display_poc,
        }
    }
}

impl NvencEncoder {
    /// Opens a session on `gpu` and configures it for `params`.
    pub fn new(gpu: Arc<Gpu>, params: &EncodeParams) -> Result<Self, Error> {
        Self::open(gpu, params, false, false)
    }

    /// H.264 in display order with explicit reference decisions. An enhancement
    /// picture uses the last reference and does not enter the reference chain.
    pub fn new_interactive(gpu: Arc<Gpu>, params: &EncodeParams) -> Result<Self, Error> {
        if params.profile.codec() == Codec::Hevc || params.b_frames != 0 || params.coding_order {
            return Err(Error::Unsupported(
                "interactive H.264 requires display order".into(),
            ));
        }
        Self::open(gpu, params, false, true)
    }

    /// Select whether subsequent P pictures can be omitted by the decoder.
    pub fn set_disposable(&mut self, disposable: bool) {
        if let Some(plan) = &mut self.interactive {
            plan.disposable = disposable;
        }
    }

    /// [`Self::new`] of a session that codes frames in place (module doc),
    /// with a state buffer: one without B pictures. `Err` where NVENC
    /// refuses the state buffer.
    pub fn new_in_place(gpu: Arc<Gpu>, params: &EncodeParams) -> Result<Self, Error> {
        if params.b_frames > 0 {
            return Err(Error::Unsupported(
                "frames coded in place in a stream with B pictures".to_owned(),
            ));
        }
        Self::open(gpu, params, true, false)
    }

    fn open(
        gpu: Arc<Gpu>,
        params: &EncodeParams,
        holds: bool,
        interactive: bool,
    ) -> Result<Self, Error> {
        let mut session = Session::open(gpu)?;
        let codec = codec_guid(params.profile.codec());
        let profile = check_params(&session, params, codec)?;
        let preset = preset_guid(params.preset)?;
        let tuning = match params.tuning {
            Tuning::HighQuality => ffi::NV_ENC_TUNING_INFO_HIGH_QUALITY,
            Tuning::LowLatency => ffi::NV_ENC_TUNING_INFO_LOW_LATENCY,
        };
        let mut config = session.preset_config(codec, preset, tuning)?.presetCfg;
        config.profileGUID = profile;
        // In coding order, B pictures one at a time where the profile and
        // NVENC have them (module doc), configured as NVENC's own would be.
        let bidirectional = params.coding_order
            && has_b_pictures(params.profile)
            && session.capability(codec, ffi::caps::NUM_MAX_BFRAMES)? >= 1;
        configure(
            &mut config,
            &EncodeParams {
                b_frames: params.b_frames.max(u32::from(bidirectional)),
                ..params.clone()
            },
        );
        let mut init = ffi::NV_ENC_INITIALIZE_PARAMS::zeroed();
        init.version = ffi::NV_ENC_INITIALIZE_PARAMS_VER;
        init.encodeGUID = codec;
        init.presetGUID = preset;
        init.encodeWidth = params.width;
        init.encodeHeight = params.height;
        let (dar_width, dar_height) = params
            .display_aspect
            .unwrap_or((params.width, params.height));
        init.darWidth = dar_width;
        init.darHeight = dar_height;
        init.frameRateNum = params.frame_rate.numerator.max(1);
        init.frameRateDen = params.frame_rate.denominator.max(1);
        init.enableEncodeAsync = 0;
        init.enablePTD = u32::from(!params.coding_order && !interactive);
        init.maxEncodeWidth = params.width;
        init.maxEncodeHeight = params.height;
        init.tuningInfo = tuning;
        init.numStateBuffers = u32::from(holds);
        session.initialize(init, config)?;
        let mut encoder = Self {
            params: params.clone(),
            slots: Vec::new(),
            next: 0,
            pending: VecDeque::new(),
            held: params.b_frames,
            submitted: 0,
            sequence_parameters: Vec::new(),
            slot_inputs: Vec::new(),
            #[cfg(test)]
            lock_types: std::cell::RefCell::default(),
            holds,
            unkept: None,
            restart: false,
            interactive: interactive.then(Interactive::default),
            coding: params
                .coding_order
                .then(|| CodingOrder::new(params.gop_length, None, bidirectional)),
            session,
            device_inputs: Vec::new(),
        };
        let count = usize::try_from(encoder.held).unwrap_or(0) + 1 + EXTRA_SLOTS;
        for _ in 0..count {
            let slot = Slot {
                input: encoder.session.create_input(
                    params.width,
                    params.height,
                    buffer_format(params.profile),
                )?,
                output: encoder.session.create_bitstream()?,
            };
            encoder.slots.push(slot);
            encoder.slot_inputs.push(None);
        }
        encoder.sequence_parameters = encoder
            .session
            .sequence_parameters(SEQUENCE_PARAMETERS_BYTES)?;
        Ok(encoder)
    }

    /// Before a frame: `Err` where a picture of the session ran past its
    /// deadline (`crate::nvidia::wait`) and NVENC still has it. Once NVENC
    /// is done with it, another session is made in its place, of the same
    /// parameters as changed since, whose first frame is an IDR picture; one
    /// not made is made at the next call.
    pub fn renew(&mut self) -> Result<(), Error> {
        let Err(stalled) = self.session.check_not_stalled() else {
            return Ok(());
        };
        if !self.session.late_work_done() {
            return Err(stalled);
        }
        let gpu = Arc::clone(&self.session.gpu);
        let mut made = Self::open(gpu, &self.params, self.holds, self.interactive.is_some())?;
        made.set_disposable(self.interactive.as_ref().is_some_and(|i| i.disposable));
        *self = made;
        Ok(())
    }

    /// What the session was made with.
    pub fn params(&self) -> &EncodeParams {
        &self.params
    }

    /// The parameter sets (VPS, SPS, PPS for HEVC; SPS, PPS for H.264),
    /// Annex B, as NVENC writes them before each IDR picture.
    pub fn sequence_parameters(&self) -> &[u8] {
        &self.sequence_parameters
    }

    /// The frames NVENC may hold before their packets come out: the B
    /// pictures before each reference.
    pub fn delay(&self) -> u32 {
        self.held
    }

    /// Encodes one frame, returning the bitstreams that come out: none
    /// while NVENC holds frames back for B pictures, then each held one in
    /// decode order, each with its own result. `Err` is a frame NVENC did
    /// not take.
    pub fn encode(&mut self, frame: &RawFrame<'_>) -> Result<Vec<Bitstream>, Error> {
        let slot_index = self.free_slot()?;
        let input = self.slots[slot_index].input;
        let pitch = self.session.upload(
            input,
            frame.luma,
            frame.chroma,
            self.row_bytes(),
            self.rows(),
        )?;
        self.submit(slot_index, input, pitch, frame.index, frame.force_idr)
    }

    /// [`Self::encode`] of `frame` in place of the last frame coded, whose
    /// packet the caller drops (module doc): the same frame again, its index
    /// the last one's, coded from NVENC's state before the last one, at the
    /// rate control's settings now. Its one packet comes out at once. `Err`
    /// is a frame not taken: where the session codes no frame in place or
    /// holds none to code again, the index is not the last frame's, or it
    /// asks an IDR picture in place of a frame that is not one, the last
    /// frame is gone with it, and the next frame is coded from NVENC's state
    /// before it; where the frame does not reach NVENC, or NVENC does not
    /// take it, the last frame stays, to code again in place.
    pub fn encode_in_place(&mut self, frame: &RawFrame<'_>) -> Result<Vec<Bitstream>, Error> {
        let unkept = self.unkept_for(frame.index, frame.force_idr)?;
        let slot_index = self.free_slot()?;
        let input = self.slots[slot_index].input;
        let pitch = self.session.upload(
            input,
            frame.luma,
            frame.chroma,
            self.row_bytes(),
            self.rows(),
        )?;
        self.code(
            slot_index,
            input,
            pitch,
            frame.index,
            unkept.idr || frame.force_idr,
            (unkept.frame_idx, unkept.planned),
        )
    }

    /// [`Self::encode_in_place`] of a frame NVENC reads where another API's
    /// GPU wrote it, as [`Self::encode_device`] takes it.
    pub fn encode_device_in_place(
        &mut self,
        frame: &DeviceFrame<'_>,
    ) -> Result<Vec<Bitstream>, Error> {
        let unkept = self.unkept_for(frame.index, frame.force_idr)?;
        let (slot_index, registered) = self.device_slot(frame)?;
        self.code(
            slot_index,
            registered,
            frame.pitch,
            frame.index,
            unkept.idr || frame.force_idr,
            (unkept.frame_idx, unkept.planned),
        )
    }

    /// Whether a frame of `index`, asking an IDR picture where `force_idr`,
    /// can be coded in place of the last frame coded, before anything of it
    /// is made ([`Self::encode_in_place`]): `Err` as that call refuses it,
    /// the last frame gone with it, so that a caller fails the frame before
    /// copying it anywhere. `Ok` leaves the last frame to code again.
    pub fn check_in_place(&mut self, index: u64, force_idr: bool) -> Result<(), Error> {
        self.unkept_for(index, force_idr).map(|_| ())
    }

    /// The last frame coded, which a frame of `index` is coded in place of,
    /// asking an IDR picture where `force_idr` ([`Self::encode_in_place`]).
    fn unkept_for(&mut self, index: u64, force_idr: bool) -> Result<Unkept, Error> {
        let why = match self.unkept {
            Some(unkept) if unkept.index != index => {
                format!("frame {index} coded in place of frame {}", unkept.index)
            }
            Some(unkept) if force_idr && unkept.picture_type != PictureType::Idr => {
                "an IDR picture coded in place of a frame that is not one".to_owned()
            }
            Some(unkept) => return Ok(unkept),
            None if !self.holds => {
                "a frame coded in place in a session without a state buffer".into()
            }
            None => "a frame coded in place of none".into(),
        };
        self.unkept = None;
        Err(Error::Unsupported(why))
    }

    /// Takes the last frame coded as the stream's (module doc): NVENC's state
    /// advances to the one after it. `Err` where NVENC refuses: then the
    /// next frame is coded as an IDR picture.
    pub fn keep(&mut self) -> Result<(), Error> {
        if self.unkept.take().is_none() {
            return Ok(());
        }
        self.submitted = self.submitted.wrapping_add(1);
        self.session
            .restore_state()
            .inspect_err(|_| self.restart = true)
    }

    /// [`Self::keep`] as a frame or the end comes, which go on where NVENC
    /// refuses, with a warning.
    fn keep_going(&mut self) {
        if let Err(e) = self.keep() {
            log::warn!(
                kind:% = e;
                "NVENC's state after a frame: {e}; the next frame is an IDR picture"
            );
        }
    }

    /// Drops the last frame coded, whose packet the caller dropped: the next
    /// frame is coded from NVENC's state before it.
    pub fn drop_last(&mut self) {
        self.unkept = None;
    }

    /// Encodes one frame NVENC reads where another API's GPU wrote it
    /// ([`DeviceFrame`]), as [`Self::encode`] encodes one it copies: the
    /// memory is registered with the session on its first frame at its
    /// pitch, and mapped for each frame until its packet comes out. The
    /// caller writes it, and waits for the writes, before the call, and not
    /// again until the frame's packet came out. `Err` is a frame NVENC did
    /// not take: memory of another GPU, too short or at a pitch NVENC does
    /// not take, or still read for a frame not out yet.
    pub fn encode_device(&mut self, frame: &DeviceFrame<'_>) -> Result<Vec<Bitstream>, Error> {
        let (slot_index, registered) = self.device_slot(frame)?;
        self.submit(
            slot_index,
            registered,
            frame.pitch,
            frame.index,
            frame.force_idr,
        )
    }

    /// The slot `frame` goes in, and its memory's registration
    /// ([`Self::encode_device`]).
    fn device_slot(&mut self, frame: &DeviceFrame<'_>) -> Result<(usize, Buffer), Error> {
        let registered = self.device_input(frame.input, frame.pitch)?;
        let in_flight =
            (self.pending.iter()).any(|&slot| self.slot_inputs[slot] == Some(registered));
        if in_flight {
            return Err(Error::Unsupported(
                "device memory NVENC still reads for a frame not out yet".to_owned(),
            ));
        }
        let slot_index = self.free_slot()?;
        self.slot_inputs[slot_index] = Some(registered);
        Ok((slot_index, registered))
    }

    /// The bytes of a frame's row: its width in samples of its bit depth.
    fn row_bytes(&self) -> usize {
        let bytes_per_sample = if self.params.profile.bit_depth() > 8 {
            2
        } else {
            1
        };
        usize::try_from(self.params.width)
            .unwrap_or(0)
            .saturating_mul(bytes_per_sample)
    }

    /// A frame's luma rows.
    fn rows(&self) -> usize {
        usize::try_from(self.params.height).unwrap_or(0)
    }

    /// The slot the next frame goes in, where its last frame is out.
    fn free_slot(&self) -> Result<usize, Error> {
        if self.pending.contains(&self.next) {
            return Err(Error::Unsupported(
                "NVENC holds more frames than it has buffers".to_owned(),
            ));
        }
        Ok(self.next)
    }

    /// `import`'s registration with the session at `pitch`: the one made
    /// for an earlier frame, else a new one, where the memory is the
    /// session's GPU's and holds a frame at that pitch.
    fn device_input(&mut self, import: &Arc<ImportedBuffer>, pitch: u32) -> Result<Buffer, Error> {
        let kept = (self.device_inputs.iter())
            .find(|d| Arc::ptr_eq(&d.import, import) && d.pitch == pitch);
        if let Some(kept) = kept {
            return Ok(kept.registered);
        }
        if !Arc::ptr_eq(import.gpu(), &self.session.gpu) {
            return Err(Error::Unsupported(
                "device memory imported on another GPU than the encoder's".to_owned(),
            ));
        }
        let rows = self.rows();
        let wide = usize::try_from(pitch).unwrap_or(0);
        let needed = wide.checked_mul(rows + rows.div_ceil(2));
        if pitch % 4 != 0 || wide < self.row_bytes() || needed.is_none_or(|n| n > import.length()) {
            return Err(Error::Unsupported(format!(
                "device memory of {} bytes for {}x{} frames at a pitch of {pitch}",
                import.length(),
                self.params.width,
                self.params.height
            )));
        }
        if self.device_inputs.len() >= MOST_DEVICE_INPUTS {
            return Err(Error::Unsupported(format!(
                "more than {MOST_DEVICE_INPUTS} device memories as NVENC's input"
            )));
        }
        let registered = self.session.register_input(
            import,
            self.params.width,
            self.params.height,
            pitch,
            buffer_format(self.params.profile),
        )?;
        self.device_inputs.push(DeviceInput {
            import: Arc::clone(import),
            pitch,
            registered,
        });
        Ok(registered)
    }

    /// Submits the frame in `input` at `pitch` into `slot_index`'s
    /// bitstream buffer, after the last frame, and reads what comes out
    /// ([`Self::encode`]).
    fn submit(
        &mut self,
        slot_index: usize,
        input: Buffer,
        pitch: u32,
        index: u64,
        force_idr: bool,
    ) -> Result<Vec<Bitstream>, Error> {
        self.keep_going();
        let frame_idx = self.submitted;
        let idr = force_idr || self.restart;
        let hevc = self.params.profile.codec() == Codec::Hevc;
        let planned = if let Some(plan) = &mut self.interactive {
            Some(plan.next(idr))
        } else {
            (self.coding.as_mut()).map(|coding| plan_of(coding.push((), index, 0, idr), hevc))
        };
        let idr = planned.map_or(idr, |plan| plan.picture_type == ffi::NV_ENC_PIC_TYPE_IDR);
        self.code(slot_index, input, pitch, index, idr, (frame_idx, planned))
            // In coding order the planner took the frame NVENC did not: the
            // next one starts again.
            .inspect_err(|_| self.restart |= self.coding.is_some() || self.interactive.is_some())
    }

    /// Codes the frame in `input` at `pitch` into `slot_index`'s bitstream
    /// buffer as `frame_idx`, with its plan in coding order, and reads what
    /// comes out; in a session that codes frames in place, without advancing
    /// NVENC's state (module doc).
    fn code(
        &mut self,
        slot_index: usize,
        input: Buffer,
        pitch: u32,
        index: u64,
        idr: bool,
        (frame_idx, planned): (u32, Option<PicturePlan>),
    ) -> Result<Vec<Bitstream>, Error> {
        let status = self.session.encode_picture(Submission::Frame {
            input,
            output: self.slots[slot_index].output,
            pitch,
            index: frame_idx,
            timestamp: index,
            idr,
            unadvanced: self.holds,
            planned,
        });
        let status = match status {
            Ok(status) => status,
            Err(e) => {
                self.slot_inputs[slot_index] = None;
                return Err(e);
            }
        };
        if !self.holds {
            self.submitted = self.submitted.wrapping_add(1);
        }
        self.restart = false;
        self.next = (slot_index + 1) % self.slots.len();
        self.pending.push_back(slot_index);
        if status == ffi::NV_ENC_ERR_NEED_MORE_INPUT {
            return Ok(Vec::new());
        }
        let bitstreams = self.drain();
        if self.holds
            && let [Ok(packet)] = bitstreams.as_slice()
        {
            self.unkept = Some(Unkept {
                index,
                frame_idx,
                idr,
                picture_type: packet.picture_type,
                planned,
            });
        }
        Ok(bitstreams)
    }

    /// Ends the stream: the last frame coded is the stream's
    /// ([`Self::keep`]), and every frame NVENC still holds comes out, each
    /// with its own result. `Err` is an end NVENC did not take.
    pub fn flush(&mut self) -> Result<Vec<Bitstream>, Error> {
        self.keep_going();
        if self.pending.is_empty() {
            return Ok(Vec::new());
        }
        self.session.encode_picture(Submission::End)?;
        Ok(self.drain())
    }

    /// Reads every pending bitstream, oldest first: NVENC fills them in
    /// decode order. Each has its own result, so a lock that fails loses
    /// no packet read before it or after it.
    fn drain(&mut self) -> Vec<Bitstream> {
        let mut bitstreams = Vec::with_capacity(self.pending.len());
        while let Some(slot_index) = self.pending.pop_front() {
            let output = self.slots[slot_index].output;
            bitstreams.push(self.read_bitstream(output));
            self.slot_inputs[slot_index] = None;
        }
        bitstreams
    }

    fn read_bitstream(&self, output: Buffer) -> Result<Packet, Error> {
        let (data, index, picture_type, average_qp) =
            self.session.lock_bitstream(output, |locked| {
                let size = usize::try_from(locked.bitstreamSizeInBytes).unwrap_or(0);
                let data = if locked.bitstreamBufferPtr.is_null() {
                    Vec::new()
                } else {
                    // SAFETY: while locked, NVENC's buffer holds the
                    // picture's `bitstreamSizeInBytes` bytes, which it
                    // wrote, from `bitstreamBufferPtr`.
                    unsafe {
                        std::slice::from_raw_parts(locked.bitstreamBufferPtr.cast::<u8>(), size)
                    }
                    .to_vec()
                };
                Ok((
                    data,
                    locked.outputTimeStamp,
                    locked.pictureType,
                    locked.frameAvgQP,
                ))
            })?;
        #[cfg(test)]
        self.lock_types.borrow_mut().push(picture_type);
        Ok(Packet {
            data,
            index,
            picture_type: PictureType::from_raw(picture_type)?,
            average_qp,
        })
    }

    /// Changes the bitrate, and the frame rate, of the running session
    /// (`nvEncReconfigureEncoder`, with no reset and no forced IDR); of one
    /// a late picture stopped, the session's made after it
    /// ([`Self::renew`]).
    pub fn reconfigure(
        &mut self,
        rate_control: RateControl,
        frame_rate: FrameRate,
    ) -> Result<(), Error> {
        let mut params = self.params.clone();
        params.rate_control = rate_control;
        params.frame_rate = frame_rate;
        if self.session.check_not_stalled().is_err() {
            self.params = params;
            return Ok(());
        }
        self.session.reconfigure(|init, config| {
            set_rate_control(&mut config.rcParams, &params);
            init.frameRateNum = frame_rate.numerator.max(1);
            init.frameRateDen = frame_rate.denominator.max(1);
        })?;
        self.params = params;
        self.sequence_parameters = self
            .session
            .sequence_parameters(SEQUENCE_PARAMETERS_BYTES)?;
        Ok(())
    }
}

/// What NVENC on a GPU encodes of one profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncodeProfileSupport {
    /// The profile.
    pub profile: Profile,
    /// The narrowest picture (`NV_ENC_CAPS_WIDTH_MIN`).
    pub min_width: u32,
    /// The shortest picture (`NV_ENC_CAPS_HEIGHT_MIN`).
    pub min_height: u32,
    /// The widest picture (`NV_ENC_CAPS_WIDTH_MAX`).
    pub max_width: u32,
    /// The tallest picture (`NV_ENC_CAPS_HEIGHT_MAX`).
    pub max_height: u32,
    /// The most B pictures in a row (`NV_ENC_CAPS_NUM_MAX_BFRAMES`); 0 for
    /// none, and always 0 for H.264 Baseline.
    pub max_b_frames: u32,
    /// Whether NVENC holds a stream to a constant bitrate
    /// (`NV_ENC_CAPS_SUPPORTED_RATECONTROL_MODES` lists CBR). A constant QP
    /// is the mode numbered 0, which the mask cannot list: it is always
    /// taken.
    pub constant_bit_rate: bool,
    /// Whether it holds one to a variable bitrate (the mask lists VBR).
    pub variable_bit_rate: bool,
    /// The most frames a picture references: 7, the most `numRefL0` names
    /// (`NV_ENC_NUM_REF_FRAMES_7`), where NVENC takes several
    /// (`NV_ENC_CAPS_SUPPORT_MULTIPLE_REF_FRAMES`); 1 where it does not.
    pub max_references: u32,
    /// Whether NVENC says it codes a frame without advancing its state
    /// (`NV_ENC_CAPS_DISABLE_ENC_STATE_ADVANCE`), which a session that codes
    /// frames in place takes ([`NvencEncoder::new_in_place`],
    /// [`codes_in_place`]); false where it does not answer.
    pub in_place: bool,
}

/// The most reference frames `numRefL0` names (`NV_ENC_NUM_REF_FRAMES_7`).
const MOST_REFERENCES: u32 = 7;

/// NVENC's GUID of `profile` where it lists it among those it encodes of
/// `codec`.
fn listed(session: &Session, codec: GUID, profile: Profile) -> Result<Option<GUID>, Error> {
    let listed = session.profile_guids(codec)?;
    Ok(profile_guid(profile).filter(|guid| listed.contains(guid)))
}

/// The profiles NVENC on `gpu` encodes, as its session lists them: each
/// codec's profile GUIDs, with 10 bits only where the codec's caps say so.
pub fn encode_profiles(gpu: Arc<Gpu>) -> Result<Vec<EncodeProfileSupport>, Error> {
    const ALL: [Profile; 5] = [
        Profile::H264ConstrainedBaseline,
        Profile::H264Main,
        Profile::H264High,
        Profile::HevcMain,
        Profile::HevcMain10,
    ];
    let session = Session::open(gpu)?;
    let codecs = session.codec_guids()?;
    let mut supported = Vec::new();
    for profile in ALL {
        let codec = codec_guid(profile.codec());
        if !codecs.contains(&codec) || listed(&session, codec, profile)?.is_none() {
            continue;
        }
        let cap = |capability| -> Result<u32, Error> {
            Ok(u32::try_from(session.capability(codec, capability)?).unwrap_or(0))
        };
        if profile.bit_depth() > 8 && cap(ffi::caps::SUPPORT_10BIT_ENCODE)? == 0 {
            continue;
        }
        // The modes' own values, bits past CONSTQP's 0, ORed.
        let rate_modes = cap(ffi::caps::SUPPORTED_RATECONTROL_MODES)?;
        supported.push(EncodeProfileSupport {
            profile,
            min_width: cap(ffi::caps::WIDTH_MIN)?,
            min_height: cap(ffi::caps::HEIGHT_MIN)?,
            max_width: cap(ffi::caps::WIDTH_MAX)?,
            max_height: cap(ffi::caps::HEIGHT_MAX)?,
            max_b_frames: if has_b_pictures(profile) {
                cap(ffi::caps::NUM_MAX_BFRAMES)?
            } else {
                0
            },
            constant_bit_rate: rate_modes & ffi::NV_ENC_PARAMS_RC_CBR.cast_unsigned() != 0,
            variable_bit_rate: rate_modes & ffi::NV_ENC_PARAMS_RC_VBR.cast_unsigned() != 0,
            max_references: if cap(ffi::caps::SUPPORT_MULTIPLE_REF_FRAMES)? != 0 {
                MOST_REFERENCES
            } else {
                1
            },
            in_place: cap(ffi::caps::DISABLE_ENC_STATE_ADVANCE).is_ok_and(|v| v != 0),
        });
    }
    Ok(supported)
}

/// Whether NVENC on `gpu` codes frames of `profile` in place: a session of
/// it at `width` by `height` at a constant QP, with a state buffer
/// ([`NvencEncoder::new_in_place`]), codes a frame, the frame again in its
/// place at another QP, and a frame after it, each one access unit. `Err`,
/// with why, where it does not.
pub fn codes_in_place(
    gpu: Arc<Gpu>,
    profile: Profile,
    width: u32,
    height: u32,
) -> Result<(), Error> {
    let at_qp = |qp| RateControl::ConstantQp {
        intra: qp,
        predicted: qp,
        bidirectional: qp,
    };
    let params = EncodeParams {
        profile,
        width,
        height,
        frame_rate: FrameRate::new(30, 1),
        rate_control: at_qp(30),
        buffer_milliseconds: 1000,
        gop_length: None,
        b_frames: 0,
        coding_order: false,
        level: None,
        cabac: None,
        full_range: false,
        colour: None,
        display_aspect: None,
        preset: 1,
        tuning: Tuning::LowLatency,
    };
    let mut encoder = NvencEncoder::new_in_place(gpu, &params)?;
    let sample = if profile.bit_depth() > 8 { 2 } else { 1 };
    let row = usize::try_from(width).unwrap_or(0) * sample;
    let rows = usize::try_from(height).unwrap_or(0);
    let luma = vec![0u8; row * rows];
    let chroma = vec![0u8; row * rows.div_ceil(2)];
    let frame = |index, force_idr| RawFrame {
        luma: (&luma, row),
        chroma: (&chroma, row),
        index,
        force_idr,
    };
    let one = |bitstreams: Vec<Bitstream>, index: u64| -> Result<(), Error> {
        match bitstreams.as_slice() {
            [Ok(packet)] if packet.index == index => Ok(()),
            [Err(e)] => Err(e.clone()),
            other => Err(Error::Unsupported(format!(
                "{} access units for frame {index}",
                other.len()
            ))),
        }
    };
    one(encoder.encode(&frame(0, true))?, 0)?;
    encoder.reconfigure(at_qp(33), params.frame_rate)?;
    one(encoder.encode_in_place(&frame(0, true))?, 0)?;
    encoder.keep()?;
    encoder.reconfigure(at_qp(30), params.frame_rate)?;
    one(encoder.encode(&frame(1, false))?, 1)?;
    encoder.keep()
}

impl Drop for NvencEncoder {
    fn drop(&mut self) {
        // Frames NVENC still holds are ended and read first: destroying
        // the session with them in flight crashed in the driver
        // (libnvcuvid, under nvEncDestroyEncoder, with lookahead on; RTX
        // 5080 Laptop GPU, driver 615.71.09, 2026-10-24).
        if !self.pending.is_empty() {
            match self.flush() {
                Ok(bitstreams) => {
                    for e in bitstreams.into_iter().filter_map(Result::err) {
                        log::warn!(kind:% = e; "{e}");
                    }
                }
                Err(e) => log::warn!(kind:% = e; "{e}"),
            }
        }
        // The session destroys its buffers, then itself, as its field
        // drops after this.
    }
}

/// The parameter set buffer's size: NVENC's limit for a sequence header
/// (`NV_MAX_SEQ_HDR_LEN`, 512) twice over, for VPS, SPS and PPS together.
const SEQUENCE_PARAMETERS_BYTES: usize = 1024;

/// NVENC's GUID for preset P`preset`, 1 to 7.
pub(crate) fn preset_guid(preset: u8) -> Result<GUID, Error> {
    Ok(match preset {
        1 => ffi::NV_ENC_PRESET_P1_GUID,
        2 => ffi::NV_ENC_PRESET_P2_GUID,
        3 => ffi::NV_ENC_PRESET_P3_GUID,
        4 => ffi::NV_ENC_PRESET_P4_GUID,
        5 => ffi::NV_ENC_PRESET_P5_GUID,
        6 => ffi::NV_ENC_PRESET_P6_GUID,
        7 => ffi::NV_ENC_PRESET_P7_GUID,
        other => return Err(Error::Unsupported(format!("NVENC preset P{other}"))),
    })
}

/// Checks `params` against what the session says it encodes, and answers
/// NVENC's GUID of the profile.
fn check_params(session: &Session, params: &EncodeParams, codec: GUID) -> Result<GUID, Error> {
    let refused = || Error::Unsupported(format!("NVENC does not encode {:?}", params.profile));
    if !session.codec_guids()?.contains(&codec) {
        return Err(refused());
    }
    let profile = listed(session, codec, params.profile)?.ok_or_else(refused)?;
    let cap = |capability| session.capability(codec, capability);
    let (min_width, min_height) = (cap(ffi::caps::WIDTH_MIN)?, cap(ffi::caps::HEIGHT_MIN)?);
    let (max_width, max_height) = (cap(ffi::caps::WIDTH_MAX)?, cap(ffi::caps::HEIGHT_MAX)?);
    let width = i32::try_from(params.width).unwrap_or(i32::MAX);
    let height = i32::try_from(params.height).unwrap_or(i32::MAX);
    if width < min_width || height < min_height || width > max_width || height > max_height {
        return Err(Error::Unsupported(format!(
            "NVENC encodes {:?} from {min_width}x{min_height} to {max_width}x{max_height}, \
             not {}x{}",
            params.profile, params.width, params.height
        )));
    }
    if params.profile.bit_depth() > 8 && cap(ffi::caps::SUPPORT_10BIT_ENCODE)? == 0 {
        return Err(Error::Unsupported(
            "NVENC does not encode 10 bits".to_owned(),
        ));
    }
    let max_b_frames = u32::try_from(cap(ffi::caps::NUM_MAX_BFRAMES)?).unwrap_or(0);
    if params.b_frames > max_b_frames || (params.b_frames > 0 && !has_b_pictures(params.profile)) {
        return Err(Error::Unsupported(format!(
            "NVENC encodes at most {max_b_frames} B pictures in a row for {:?}",
            params.profile
        )));
    }
    if params.cabac == Some(true) && cap(ffi::caps::SUPPORT_CABAC)? == 0 {
        return Err(Error::Unsupported("NVENC has no CABAC".to_owned()));
    }
    Ok(profile)
}

/// Sets the rate control `params` ask for in `rc`, keeping the preset's
/// other choices: QPs to 51, rates of at least one bit a second, and a peak
/// no lower than the average.
fn set_rate_control(rc: &mut ffi::NV_ENC_RC_PARAMS, params: &EncodeParams) {
    rc.version = ffi::NV_ENC_RC_PARAMS_VER;
    let qp = |qp: u8| u32::from(qp.min(51));
    let rates = |average: u32, peak: u32| (average.max(1), peak.max(average).max(1));
    let (mode, (average, peak), quality) = match params.rate_control {
        RateControl::ConstantQp {
            intra,
            predicted,
            bidirectional,
        } => {
            rc.constQP = ffi::NV_ENC_QP {
                qpInterP: qp(predicted),
                qpInterB: qp(bidirectional),
                qpIntra: qp(intra),
            };
            (ffi::NV_ENC_PARAMS_RC_CONSTQP, (0, 0), 0)
        }
        RateControl::ConstantBitRate {
            bits_per_second: rate,
        } => (ffi::NV_ENC_PARAMS_RC_CBR, rates(rate, rate), 0),
        RateControl::VariableBitRate {
            average_bits_per_second: average,
            peak_bits_per_second: peak,
        } => (ffi::NV_ENC_PARAMS_RC_VBR, rates(average, peak), 0),
        RateControl::QualityVariableBitRate {
            average_bits_per_second: average,
            peak_bits_per_second: peak,
            quality,
        } => (ffi::NV_ENC_PARAMS_RC_VBR, rates(average, peak), quality),
    };
    rc.rateControlMode = mode;
    rc.averageBitRate = average;
    rc.maxBitRate = peak;
    rc.targetQuality = quality;
    // The VBV buffer holds as long at the peak as the session asks, a
    // second unless a hard limit needs less, and starts three quarters
    // full, as the VA-API crate sizes its HRD buffer, for the same
    // streams on either. NVENC's VBR runs its first second near its peak
    // whatever the buffer: peaking at 1.5 times the average, with NVENC's
    // default buffer, a second's or half a second's, it came to 1.45 to
    // 1.65 times the average (RTX 5080 Laptop GPU, 2026-10-25). So the
    // session peaks near the average (the codec crate's
    // `encode/session.rs`).
    let peak = u64::from(rc.maxBitRate);
    let buffer = u32::try_from(peak * u64::from(params.buffer_milliseconds) / 1000)
        .unwrap_or(u32::MAX)
        .max(1);
    rc.vbvBufferSize = buffer;
    rc.vbvInitialDelay = buffer / 4 * 3;
}

/// Makes `config`, a preset's of the profile, encode what else `params` ask
/// for.
pub(crate) fn configure(config: &mut ffi::NV_ENC_CONFIG, params: &EncodeParams) {
    config.version = ffi::NV_ENC_CONFIG_VER;
    // B pictures need a finite GOP (the header: with an infinite GOP
    // "frameIntervalP should be set to 1"). Ours, with none asked for: a
    // GOP longer than any session runs, so that NVENC places no IDR
    // picture of its own.
    let gop = params.gop_length.unwrap_or(if params.b_frames > 0 {
        0x7fff_ffff
    } else {
        ffi::NVENC_INFINITE_GOPLENGTH
    });
    config.gopLength = gop;
    config.frameIntervalP = i32::try_from(params.b_frames + 1).unwrap_or(1);
    set_rate_control(&mut config.rcParams, params);
    // Ours: no lookahead. P6 and P7 at high quality turn it on, 28 frames
    // deep (RTX 5080 Laptop GPU, 2026-10-24), and NVENC then writes a frame only
    // that many frames after it, which a session's guest does not expect
    // of a hardware encoder. A picture locked before that failed with
    // NV_ENC_ERR_INVALID_PARAM.
    config.rcParams.flags = ffi::bits::rc::enableLookahead.put(config.rcParams.flags, 0);
    config.rcParams.lookaheadDepth = 0;
    let vui = |vui: &mut ffi::NV_ENC_CONFIG_H264_VUI_PARAMETERS| {
        vui.videoSignalTypePresentFlag = 1;
        vui.videoFormat = ffi::NV_ENC_VUI_VIDEO_FORMAT_UNSPECIFIED;
        vui.videoFullRangeFlag = u32::from(params.full_range);
        match params.colour {
            Some((primaries, transfer, matrix)) => {
                vui.colourDescriptionPresentFlag = 1;
                vui.colourPrimaries = primaries.into();
                vui.transferCharacteristics = transfer.into();
                vui.colourMatrix = matrix.into();
            }
            None => vui.colourDescriptionPresentFlag = 0,
        }
    };
    let level = params.level.unwrap_or(ffi::NV_ENC_LEVEL_AUTOSELECT);
    let depth = if params.profile.bit_depth() > 8 {
        ffi::NV_ENC_BIT_DEPTH_10
    } else {
        ffi::NV_ENC_BIT_DEPTH_8
    };
    if params.profile.codec() == Codec::Hevc {
        // SAFETY: the union's HEVC member, for an HEVC session; every bit
        // pattern of its integers is valid.
        let hevc = unsafe { &mut config.encodeCodecConfig.hevcConfig };
        hevc.level = level;
        hevc.tier = 0;
        hevc.idrPeriod = gop;
        hevc.flags = ffi::bits::hevc::repeatSPSPPS.put(hevc.flags, 1);
        hevc.flags = ffi::bits::hevc::chromaFormatIDC.put(hevc.flags, 1);
        hevc.useBFramesAsRef = ffi::NV_ENC_BFRAME_REF_MODE_DISABLED;
        hevc.outputBitDepth = depth;
        hevc.inputBitDepth = depth;
        vui(&mut hevc.hevcVUIParameters);
    } else {
        // SAFETY: the union's H.264 member, for an H.264 session; every
        // bit pattern of its integers is valid.
        let h264 = unsafe { &mut config.encodeCodecConfig.h264Config };
        h264.level = level;
        h264.idrPeriod = gop;
        h264.flags = ffi::bits::h264::repeatSPSPPS.put(h264.flags, 1);
        h264.chromaFormatIDC = 1;
        h264.useBFramesAsRef = ffi::NV_ENC_BFRAME_REF_MODE_DISABLED;
        h264.outputBitDepth = depth;
        h264.inputBitDepth = depth;
        h264.entropyCodingMode = if params.cabac.unwrap_or(true)
            && params.profile != Profile::H264ConstrainedBaseline
        {
            ffi::NV_ENC_H264_ENTROPY_CODING_MODE_CABAC
        } else {
            ffi::NV_ENC_H264_ENTROPY_CODING_MODE_CAVLC
        };
        vui(&mut h264.h264VUIParameters);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn interactive_pictures_follow_the_guests_reference_decisions() {
        let mut plan = Interactive::default();
        for (key, disposable, kind, poc) in [
            (false, true, ffi::NV_ENC_PIC_TYPE_IDR, 0),
            (false, true, ffi::NV_ENC_PIC_TYPE_P, 2),
            (false, false, ffi::NV_ENC_PIC_TYPE_P, 4),
            (true, true, ffi::NV_ENC_PIC_TYPE_IDR, 0),
            (false, false, ffi::NV_ENC_PIC_TYPE_P, 2),
        ] {
            plan.disposable = disposable;
            let picture = plan.next(key);
            assert_eq!(picture.picture_type, kind);
            assert_eq!(
                picture.reference,
                kind == ffi::NV_ENC_PIC_TYPE_IDR || !disposable
            );
            assert_eq!(picture.display_poc, poc);
        }
    }

    pub(crate) fn params(profile: Profile) -> EncodeParams {
        EncodeParams {
            profile,
            width: 640,
            height: 360,
            frame_rate: FrameRate::new(30, 1),
            rate_control: RateControl::ConstantBitRate {
                bits_per_second: 2_000_000,
            },
            buffer_milliseconds: 1000,
            gop_length: Some(30),
            b_frames: 2,
            coding_order: false,
            level: None,
            cabac: None,
            full_range: true,
            colour: Some((1, 1, 1)),
            display_aspect: None,
            preset: 4,
            tuning: Tuning::HighQuality,
        }
    }

    #[test]
    fn a_config_asks_for_what_the_params_say() {
        let mut config = ffi::NV_ENC_CONFIG::zeroed();
        configure(&mut config, &params(Profile::H264High));
        assert_eq!(config.version, ffi::NV_ENC_CONFIG_VER);
        assert_eq!((config.gopLength, config.frameIntervalP), (30, 3));
        assert_eq!(config.rcParams.rateControlMode, ffi::NV_ENC_PARAMS_RC_CBR);
        assert_eq!(config.rcParams.averageBitRate, 2_000_000);
        // SAFETY: an H.264 config was made.
        let h264 = unsafe { config.encodeCodecConfig.h264Config };
        assert_eq!(h264.idrPeriod, 30);
        assert_eq!(
            h264.entropyCodingMode,
            ffi::NV_ENC_H264_ENTROPY_CODING_MODE_CABAC
        );
        assert_eq!(h264.h264VUIParameters.videoFullRangeFlag, 1);
        assert_eq!(h264.h264VUIParameters.colourPrimaries, 1);
        assert_eq!(h264.flags & ffi::bits::h264::repeatSPSPPS.mask(), 1 << 12);
    }

    #[test]
    fn baseline_is_cavlc_and_hevc_main_10_is_ten_bits() {
        let mut config = ffi::NV_ENC_CONFIG::zeroed();
        let mut baseline = params(Profile::H264ConstrainedBaseline);
        baseline.cabac = Some(true);
        configure(&mut config, &baseline);
        // SAFETY: an H.264 config was made.
        let h264 = unsafe { config.encodeCodecConfig.h264Config };
        assert_eq!(
            h264.entropyCodingMode,
            ffi::NV_ENC_H264_ENTROPY_CODING_MODE_CAVLC
        );
        let mut config = ffi::NV_ENC_CONFIG::zeroed();
        configure(&mut config, &params(Profile::HevcMain10));
        // SAFETY: an HEVC config was made.
        let hevc = unsafe { config.encodeCodecConfig.hevcConfig };
        assert_eq!(hevc.outputBitDepth, ffi::NV_ENC_BIT_DEPTH_10);
        assert_eq!(hevc.flags & ffi::bits::hevc::chromaFormatIDC.mask(), 1 << 9);
    }

    /// NVENC's rate control of each of the encoders': QPs held to 51, a rate
    /// of at least one bit a second, a peak no lower than the average, and a
    /// QVBR as a VBR at its target quality.
    #[test]
    fn rate_controls_are_held_to_what_nvenc_takes() {
        let made = |rate_control| {
            let mut config = ffi::NV_ENC_CONFIG::zeroed();
            let params = EncodeParams {
                rate_control,
                ..params(Profile::H264Main)
            };
            set_rate_control(&mut config.rcParams, &params);
            config.rcParams
        };
        let rc = made(RateControl::ConstantQp {
            intra: 20,
            predicted: 52,
            bidirectional: 60,
        });
        assert_eq!(rc.rateControlMode, ffi::NV_ENC_PARAMS_RC_CONSTQP);
        let qp = rc.constQP;
        assert_eq!((qp.qpIntra, qp.qpInterP, qp.qpInterB), (20, 51, 51));
        assert_eq!((rc.averageBitRate, rc.maxBitRate), (0, 0));
        let (cbr, vbr) = (ffi::NV_ENC_PARAMS_RC_CBR, ffi::NV_ENC_PARAMS_RC_VBR);
        for (rate, mode, rates, quality) in [
            (
                RateControl::ConstantBitRate { bits_per_second: 0 },
                cbr,
                (1, 1),
                0,
            ),
            (
                RateControl::VariableBitRate {
                    average_bits_per_second: 4_000_000,
                    peak_bits_per_second: 3_000_000,
                },
                vbr,
                (4_000_000, 4_000_000),
                0,
            ),
            (
                RateControl::QualityVariableBitRate {
                    average_bits_per_second: 4_000_000,
                    peak_bits_per_second: 6_000_000,
                    quality: 23,
                },
                vbr,
                (4_000_000, 6_000_000),
                23,
            ),
        ] {
            let rc = made(rate);
            assert_eq!(rc.rateControlMode, mode, "{rate:?}");
            assert_eq!((rc.averageBitRate, rc.maxBitRate), rates, "{rate:?}");
            assert_eq!(rc.targetQuality, quality, "{rate:?}");
        }
    }

    /// A frame of `params`' size and depth: noise that moves with `n`.
    pub(crate) fn noise(params: &EncodeParams, n: u64) -> (Vec<u8>, Vec<u8>, usize) {
        let sample = if params.profile.bit_depth() > 8 { 2 } else { 1 };
        let row = params.width as usize * sample;
        let rows = params.height as usize;
        let mut seed = n.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as u8
        };
        let luma = (0..row * rows).map(|_| next()).collect();
        let chroma = (0..row * rows.div_ceil(2)).map(|_| next()).collect();
        (luma, chroma, row)
    }

    /// What `pictures_of` answers for each picture, in the order its doc
    /// lists.
    type PictureOrder = (bool, u32, u32, usize, u8);

    /// Each picture of an Annex-B access unit of `hevc` or H.264: whether
    /// it is a reference (H.264's `nal_ref_idc` above 0, HEVC's `TRAIL_R`
    /// or IRAP), its order count (its `pic_order_cnt_lsb`, or H.264's POC
    /// type 2's from its `frame_num`) and the count it wraps at; the
    /// stream's `max_num_reorder_frames` (HEVC's
    /// `sps_max_num_reorder_pics`); and H.264's `pic_order_cnt_type` (0 for
    /// HEVC), from the parameter sets the units before it carried, kept in
    /// `sets`.
    fn pictures_of(
        hevc: bool,
        au: &[u8],
        sets: &mut (Vec<Vec<u8>>, Vec<Vec<u8>>),
    ) -> Result<Vec<PictureOrder>, Box<dyn std::error::Error>> {
        use crate::codec::{h264, hevc as h265};
        let mut out = Vec::new();
        for unit in crate::codec::encode::nal::split_annex_b(au) {
            let kind = if hevc {
                (unit[0] >> 1) & 0x3f
            } else {
                unit[0] & 0x1f
            };
            match (hevc, kind) {
                (false, 7) | (true, 33) => sets.0 = vec![unit.to_vec()],
                (false, 8) | (true, 34) => sets.1 = vec![unit.to_vec()],
                (false, 1 | 5) => {
                    let sps = Arc::new(h264::sps::Sps::parse(&sets.0[0])?);
                    let pps = Arc::new(h264::pps::Pps::parse(&sets.1[0], |_| {
                        Some(Arc::clone(&sps))
                    })?);
                    let nal = h264::nal::NalUnit::new(unit)?;
                    let slice = h264::slice::SliceHeader::parse(
                        nal,
                        |_| Some(Arc::clone(&pps)),
                        |_| Some(Arc::clone(&sps)),
                    )?;
                    let reorder = sps.max_num_reorder_frames();
                    let reference = slice.nal_ref_idc > 0;
                    // POC type 2's count, from frame_num (8.2.1.3), the
                    // pictures here being within frame_num's first wrap.
                    let (count, wrap) = if sps.pic_order_cnt_type == 2 {
                        let frames = 1u32 << (sps.log2_max_frame_num_minus4 + 4);
                        let count = 2 * slice.frame_num - u32::from(!reference);
                        (count, 2 * frames)
                    } else {
                        let wrap = 1 << (sps.log2_max_pic_order_cnt_lsb_minus4 + 4);
                        (slice.pic_order_cnt_lsb, wrap)
                    };
                    out.push((reference, count, wrap, reorder, sps.pic_order_cnt_type));
                }
                (true, 0..=21) => {
                    let sps = Arc::new(h265::sps::Sps::parse(&sets.0[0])?);
                    let pps = Arc::new(h265::pps::Pps::parse(&sets.1[0])?);
                    let nal = h265::nal::NalUnit::new(unit)?;
                    let slice = h265::slice::SliceHeader::parse(
                        nal,
                        |_| Some(Arc::clone(&pps)),
                        |_| Some(Arc::clone(&sps)),
                        None,
                    )?;
                    let reorder = usize::from(sps.highest_ordering().max_num_reorder_pics);
                    let wrap = 1 << (sps.log2_max_pic_order_cnt_lsb_minus4 + 4);
                    let reference = kind % 2 == 1 || kind >= 16;
                    out.push((reference, slice.slice_pic_order_cnt_lsb, wrap, reorder, 0));
                }
                _ => {}
            }
        }
        Ok(out)
    }

    /// Each enhancement picture is a disposable P picture even when the
    /// guest changes the quantizer between it and the preceding reference.
    /// The type each access unit answers is the one planned, and its slices
    /// say the same: an IDR picture's are I slices with `frame_num` 0 after
    /// the parameter sets, and a P picture's are P slices, `nal_ref_idc` 0
    /// where it is disposable, whose `frame_num` is one past the last
    /// reference's (H.264 7.4.3, frames with no gaps).
    #[test]
    #[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
    fn interactive_h264_keeps_only_the_base_layer_as_references()
    -> Result<(), Box<dyn std::error::Error>> {
        let gpu = Arc::new(crate::nvidia::cuda::Gpu::open(
            &crate::nvidia::cuda::GpuSelector::First,
        )?);
        let rate = |qp| RateControl::ConstantQp {
            intra: qp,
            predicted: qp,
            bidirectional: qp,
        };
        for (profile, cabac) in [
            (Profile::H264ConstrainedBaseline, false),
            (Profile::H264Main, false),
            (Profile::H264Main, true),
            (Profile::H264High, false),
            (Profile::H264High, true),
        ] {
            let params = EncodeParams {
                b_frames: 0,
                gop_length: None,
                rate_control: rate(30),
                cabac: Some(cabac),
                preset: 1,
                tuning: Tuning::HighQuality,
                ..params(profile)
            };
            let mut encoder = NvencEncoder::new_interactive(Arc::clone(&gpu), &params)?;
            let mut sets = (Vec::new(), Vec::new());
            let mut slice_sets = (Vec::new(), Vec::new());
            let mut reference_frame_num = 0;
            let mut references = 0;
            let mut after_disposable = None;
            for index in 0..16 {
                let disposable = index % 2 == 1;
                encoder.set_disposable(disposable);
                encoder.reconfigure(rate(if disposable { 33 } else { 30 }), params.frame_rate)?;
                let (luma, chroma, row) = noise(&params, index);
                let packets = encoder.encode(&RawFrame {
                    luma: (&luma, row),
                    chroma: (&chroma, row),
                    index,
                    force_idr: index == 8,
                })?;
                assert_eq!(packets.len(), 1);
                let packet = packets.into_iter().next().unwrap()?;
                assert_eq!(packet.index, index);
                let pictures = pictures_of(false, &packet.data, &mut sets)?;
                assert_eq!(pictures.len(), 1);
                assert_eq!(pictures[0].0, !disposable, "{profile:?} frame {index}");
                let expected = match index {
                    0 | 8 => PictureType::Idr,
                    _ if disposable => PictureType::NonReferencePredicted,
                    _ => PictureType::Predicted,
                };
                assert_eq!(packet.picture_type, expected, "{profile:?} frame {index}");
                let what = format!("{profile:?} frame {index}");
                let idr = expected == PictureType::Idr;
                let (kind, frame_num) = if idr {
                    (crate::codec::h264::slice::SliceType::I, 0)
                } else {
                    (
                        crate::codec::h264::slice::SliceType::P,
                        reference_frame_num + 1,
                    )
                };
                if disposable {
                    println!(
                        "LOCK {what}: a P picture nothing predicts from; the lock answers {:?}",
                        encoder.lock_types.borrow().last()
                    );
                }
                let units = crate::codec::encode::nal::split_annex_b(&packet.data);
                let parameter_sets = units.iter().any(|unit| matches!(unit[0] & 0x1f, 7 | 8));
                assert_eq!(parameter_sets, idr, "{what}: parameter sets");
                let slices = h264_slices_of(&packet.data, &mut slice_sets)?;
                assert!(!slices.is_empty(), "{what}");
                for slice in &slices {
                    assert_eq!(slice.idr, idr, "{what}");
                    assert_eq!(slice.nal_ref_idc > 0, !disposable, "{what}");
                    assert_eq!(slice.slice_type, kind, "{what}");
                    assert_eq!(slice.frame_num, frame_num, "{what}");
                    if !idr && !disposable {
                        let entries = usize::from(slice.num_ref_idx_l0_active_minus1) + 1;
                        assert!(slice.list_modifications[0].is_empty(), "{what}");
                        assert!(entries <= references, "{what}");
                    }
                }
                if disposable {
                    after_disposable = Some(frame_num);
                } else {
                    if idr {
                        references = 0;
                    } else if let Some(skipped) = after_disposable {
                        assert_eq!(frame_num, skipped, "{what}");
                    }
                    after_disposable = None;
                    reference_frame_num = frame_num;
                    references += 1;
                }
            }
            assert!(encoder.flush()?.is_empty());
        }
        Ok(())
    }

    /// A session in coding order ([`EncodeParams::coding_order`]) codes
    /// frames sent as AppleGVA's encoders send them with reordering allowed,
    /// each reference before the frame shown ahead of it (`0 2 1 4 3 ... 14
    /// 13 15`): each packet is its frame's, out as the frame goes in; a frame
    /// sent after a later one is a B picture, no reference; each picture's
    /// order count follows its place (H.264's twice it), and the SPS lets a
    /// frame come out of display order. H.264 High and HEVC Main. The same
    /// frames sent in display order with `coding_order` set code as
    /// references in order, at their places' order counts; Baseline's too,
    /// which NVENC codes at POC type 2, whose order counts follow the order
    /// frames are coded in, so a Baseline frame sent behind a later one would
    /// not be shown before it (docs/video/bugs.md, B103).
    #[test]
    #[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
    fn frames_in_coding_order_keep_their_places() -> Result<(), Box<dyn std::error::Error>> {
        let gpu = Arc::new(crate::nvidia::cuda::Gpu::open(
            &crate::nvidia::cuda::GpuSelector::First,
        )?);
        let mut reordered = vec![0u64];
        for pair in 0..7 {
            reordered.extend([pair * 2 + 2, pair * 2 + 1]);
        }
        reordered.push(15);
        let in_order: Vec<u64> = (0..16).collect();
        for (profile, places) in [
            (Profile::H264High, &reordered),
            (Profile::HevcMain, &reordered),
            (Profile::H264ConstrainedBaseline, &in_order),
            (Profile::H264High, &in_order),
            (Profile::HevcMain, &in_order),
        ] {
            let what = format!("{profile:?} places {places:?}");
            let params = EncodeParams {
                b_frames: 0,
                coding_order: true,
                gop_length: None,
                cabac: None,
                ..params(profile)
            };
            let hevc = profile.codec() == Codec::Hevc;
            let mut encoder = NvencEncoder::new(Arc::clone(&gpu), &params)?;
            let mut sets = (Vec::new(), Vec::new());
            for (n, &place) in places.iter().enumerate() {
                let (luma, chroma, row) = noise(&params, place);
                let packets = encoder.encode(&RawFrame {
                    luma: (&luma, row),
                    chroma: (&chroma, row),
                    index: place,
                    force_idr: false,
                })?;
                assert_eq!(packets.len(), 1, "{what} frame {n}");
                let packet = packets.into_iter().next().unwrap()?;
                assert_eq!(packet.index, place, "{what} frame {n}");
                let pictures = pictures_of(hevc, &packet.data, &mut sets)?;
                assert_eq!(pictures.len(), 1, "{what} frame {n}");
                let (reference, lsb, wrap, reorder, poc_type) = pictures[0];
                // NVENC chooses H.264's POC type itself: 2 for Baseline, whose
                // order counts follow the order frames are coded in.
                assert_eq!(
                    poc_type == 2,
                    profile == Profile::H264ConstrainedBaseline,
                    "{what} frame {n}: POC type {poc_type}"
                );
                let behind = n > 0 && place < places[n - 1];
                assert_eq!(reference, !behind, "{what} frame {n}");
                let scale = if hevc { 1 } else { 2 };
                assert_eq!(
                    u64::from(lsb),
                    place * scale % u64::from(wrap),
                    "{what} frame {n}"
                );
                assert!(
                    reorder >= 1 || !has_b_pictures(profile),
                    "{what} frame {n}: the SPS's reorder {reorder}"
                );
                let want = match (n, behind, has_b_pictures(profile)) {
                    (0, _, _) => PictureType::Idr,
                    (_, false, _) => PictureType::Predicted,
                    (_, true, true) => PictureType::Bidirectional,
                    (_, true, false) => PictureType::NonReferencePredicted,
                };
                assert_eq!(packet.picture_type, want, "{what} frame {n}");
            }
            assert!(encoder.flush()?.is_empty(), "{what}");
        }
        Ok(())
    }

    /// The slice headers of an H.264 access unit `au`, from the parameter
    /// sets the units before them carried, kept in `sets`.
    fn h264_slices_of(
        au: &[u8],
        sets: &mut (Vec<Vec<u8>>, Vec<Vec<u8>>),
    ) -> Result<Vec<crate::codec::h264::slice::SliceHeader>, Box<dyn std::error::Error>> {
        use crate::codec::h264;
        let mut out = Vec::new();
        for unit in crate::codec::encode::nal::split_annex_b(au) {
            match unit[0] & 0x1f {
                7 => sets.0 = vec![unit.to_vec()],
                8 => sets.1 = vec![unit.to_vec()],
                1 | 5 => {
                    let sps = Arc::new(h264::sps::Sps::parse(&sets.0[0])?);
                    let pps = Arc::new(h264::pps::Pps::parse(&sets.1[0], |_| {
                        Some(Arc::clone(&sps))
                    })?);
                    let nal = h264::nal::NalUnit::new(unit)?;
                    out.push(h264::slice::SliceHeader::parse(
                        nal,
                        |_| Some(Arc::clone(&pps)),
                        |_| Some(Arc::clone(&sps)),
                    )?);
                }
                _ => {}
            }
        }
        Ok(out)
    }

    /// Each access unit of a session in coding order answers the type its
    /// picture was planned as, and its slices say the same. H.264 Baseline's
    /// frames sent behind a later one are P pictures nothing predicts from,
    /// sent as P pictures with `refPicFlag` 0 ([`plan_of`]): P slices of
    /// `nal_ref_idc` 0, not IDR, with no parameter sets, and the reference
    /// after one neither counts it in its `frame_num` nor lists more entries
    /// than the references before it. The others are references, the first
    /// an IDR picture of I slices, and each picture's `frame_num` is one past
    /// the last reference's (H.264 7.4.3, frames with no gaps). The type
    /// NVENC's lock answers for each frame sent behind is printed. Order
    /// counts are not checked: NVENC codes Baseline at POC type 2
    /// (docs/video/bugs.md, B103).
    #[test]
    #[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
    fn frames_in_coding_order_answer_their_planned_types() -> Result<(), Box<dyn std::error::Error>>
    {
        let gpu = Arc::new(crate::nvidia::cuda::Gpu::open(
            &crate::nvidia::cuda::GpuSelector::First,
        )?);
        let mut places = vec![0u64];
        for pair in 0..7 {
            places.extend([pair * 2 + 2, pair * 2 + 1]);
        }
        places.push(15);
        let params = EncodeParams {
            b_frames: 0,
            coding_order: true,
            gop_length: None,
            cabac: None,
            ..params(Profile::H264ConstrainedBaseline)
        };
        let mut encoder = NvencEncoder::new(Arc::clone(&gpu), &params)?;
        let mut sets = (Vec::new(), Vec::new());
        let mut reference_frame_num = 0;
        let mut references = 0;
        let mut after_behind = None;
        for (n, &place) in places.iter().enumerate() {
            let what = format!("frame {n} at place {place}");
            let (luma, chroma, row) = noise(&params, place);
            let packets = encoder.encode(&RawFrame {
                luma: (&luma, row),
                chroma: (&chroma, row),
                index: place,
                force_idr: false,
            })?;
            assert_eq!(packets.len(), 1, "{what}");
            let packet = packets.into_iter().next().unwrap()?;
            assert_eq!(packet.index, place, "{what}");
            let behind = n > 0 && place < places[n - 1];
            let idr = n == 0;
            let expected = if idr {
                PictureType::Idr
            } else if behind {
                PictureType::NonReferencePredicted
            } else {
                PictureType::Predicted
            };
            assert_eq!(packet.picture_type, expected, "{what}");
            let (kind, frame_num) = if idr {
                (crate::codec::h264::slice::SliceType::I, 0)
            } else {
                (
                    crate::codec::h264::slice::SliceType::P,
                    reference_frame_num + 1,
                )
            };
            if behind {
                println!(
                    "LOCK {what}: a P picture nothing predicts from; the lock answers {:?}",
                    encoder.lock_types.borrow().last()
                );
            }
            let units = crate::codec::encode::nal::split_annex_b(&packet.data);
            let parameter_sets = units.iter().any(|unit| matches!(unit[0] & 0x1f, 7 | 8));
            assert_eq!(parameter_sets, idr, "{what}: parameter sets");
            let slices = h264_slices_of(&packet.data, &mut sets)?;
            assert!(!slices.is_empty(), "{what}");
            for slice in &slices {
                assert_eq!(slice.idr, idr, "{what}");
                assert_eq!(slice.nal_ref_idc > 0, !behind, "{what}");
                assert_eq!(slice.slice_type, kind, "{what}");
                assert_eq!(slice.frame_num, frame_num, "{what}");
                if !idr && !behind {
                    let entries = usize::from(slice.num_ref_idx_l0_active_minus1) + 1;
                    assert!(slice.list_modifications[0].is_empty(), "{what}");
                    assert!(entries <= references, "{what}");
                }
            }
            if behind {
                after_behind = Some(frame_num);
            } else {
                if idr {
                    references = 0;
                } else if let Some(skipped) = after_behind {
                    assert_eq!(frame_num, skipped, "{what}");
                }
                after_behind = None;
                reference_frame_num = frame_num;
                references += 1;
            }
        }
        assert!(encoder.flush()?.is_empty());
        Ok(())
    }

    /// A session in coding order that codes frames in place
    /// ([`NvencEncoder::new_in_place`]), as the guest's HEVC driver sends the
    /// plug-in's frames with reordering allowed (`0 2 1 4 3 6 5`), P picture
    /// 2 and B picture 1 each coded again in its place: each try is its
    /// frame's, of the first try's picture type, order count and reference
    /// flag, and the frames after it keep theirs. HEVC Main.
    #[test]
    #[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
    fn frames_in_coding_order_are_coded_again_in_place() -> Result<(), Box<dyn std::error::Error>> {
        let gpu = Arc::new(crate::nvidia::cuda::Gpu::open(
            &crate::nvidia::cuda::GpuSelector::First,
        )?);
        let params = EncodeParams {
            b_frames: 0,
            coding_order: true,
            gop_length: None,
            cabac: None,
            ..params(Profile::HevcMain)
        };
        let mut encoder = NvencEncoder::new_in_place(Arc::clone(&gpu), &params)?;
        let mut sets = (Vec::new(), Vec::new());
        let sends: [(u64, bool); 9] = [
            (0, false),
            (2, false),
            (2, true),
            (1, false),
            (1, true),
            (4, false),
            (3, false),
            (6, false),
            (5, false),
        ];
        let mut tries: Vec<(PictureType, bool)> = Vec::new();
        for (n, &(place, again)) in sends.iter().enumerate() {
            let (luma, chroma, row) = noise(&params, place);
            let frame = RawFrame {
                luma: (&luma, row),
                chroma: (&chroma, row),
                index: place,
                force_idr: false,
            };
            let packets = if again {
                encoder.encode_in_place(&frame)?
            } else {
                encoder.encode(&frame)?
            };
            assert_eq!(packets.len(), 1, "try {n}");
            let packet = packets.into_iter().next().unwrap()?;
            assert_eq!(packet.index, place, "try {n}");
            let pictures = pictures_of(true, &packet.data, &mut sets)?;
            assert_eq!(pictures.len(), 1, "try {n}");
            let (reference, lsb, _, reorder, _) = pictures[0];
            assert_eq!(u64::from(lsb), place, "try {n}");
            assert_eq!(reference, place % 2 == 0, "try {n}");
            assert!(reorder >= 1, "try {n}: the SPS's reorder {reorder}");
            if again {
                assert_eq!(
                    (packet.picture_type, reference),
                    tries[n - 1],
                    "try {n} against the first"
                );
            }
            tries.push((packet.picture_type, reference));
        }
        assert_eq!(tries[0].0, PictureType::Idr);
        assert!(encoder.flush()?.is_empty());
        Ok(())
    }

    /// What a raw `nvEncLockBitstream` answers for a 4K picture, in turn:
    /// with `doNotWait` as soon as the picture is submitted, with
    /// `doNotWait` 40 ms later, and waiting 40 ms later; each with how long
    /// the call took, its status, size and first bytes (`nvenc::locks`).
    /// Run by hand on the NVIDIA host.
    #[test]
    #[ignore = "needs an NVIDIA GPU: run on the NVIDIA host, with --nocapture"]
    fn what_each_lock_returns() -> Result<(), Error> {
        use crate::core::runtime::{Runtime, StdRuntime};

        use crate::nvidia::cuda::GpuSelector;
        use crate::nvidia::nvenc::{BufferKind, Submission};

        let gpu = Arc::new(Gpu::open(&GpuSelector::First)?);
        let params = EncodeParams {
            width: 3840,
            height: 2160,
            b_frames: 0,
            coding_order: false,
            ..params(Profile::HevcMain)
        };
        let mut encoder = NvencEncoder::new(Arc::clone(&gpu), &params)?;
        let session = &encoder.session;
        let api = &session.nvenc.api;
        let (lock, unlock) = (
            api.nvEncLockBitstream.unwrap(),
            api.nvEncUnlockBitstream.unwrap(),
        );
        let frames: Vec<_> = (0..4).map(|n| noise(&params, n)).collect();
        for n in 0..12u32 {
            let (luma, chroma, row) = &frames[usize::try_from(n % 4).unwrap_or(0)];
            let row = *row;
            let Slot { input, output } = encoder.slots[usize::try_from(n).unwrap_or(0) % 2];
            let pitch = session.upload(input, (luma, row), (chroma, row), row, 2160)?;
            let submitting = StdRuntime.now();
            session.encode_picture(Submission::Frame {
                input,
                output,
                pitch,
                index: n,
                timestamp: u64::from(n),
                idr: (n / 3) % 2 == 0,
                unadvanced: false,
                planned: None,
            })?;
            let submit = StdRuntime.elapsed_since(submitting).as_micros();
            let handle = session.output(output, &[BufferKind::Bitstream])?;
            let _current = gpu.push()?;
            // 0: doNotWait at once; 1: doNotWait once the encode is surely
            // done; 2: a waiting lock then.
            let mode = n % 3;
            if mode > 0 {
                std::thread::sleep(std::time::Duration::from_millis(40));
            }
            let mut locked = ffi::NV_ENC_LOCK_BITSTREAM::zeroed();
            locked.version = ffi::NV_ENC_LOCK_BITSTREAM_VER;
            if mode < 2 {
                locked.flags = ffi::bits::lock::doNotWait.put(0, 1);
            }
            locked.outputBitstream = handle;
            let calling = StdRuntime.now();
            // SAFETY: a live session and its submitted output buffer.
            let status = unsafe { lock(session.encoder, &raw mut locked) };
            let call = StdRuntime.elapsed_since(calling).as_micros();
            let head = if status == ffi::NV_ENC_SUCCESS && !locked.bitstreamBufferPtr.is_null() {
                let size = usize::try_from(locked.bitstreamSizeInBytes)
                    .unwrap_or(0)
                    .min(8);
                // SAFETY: the locked buffer's first bytes, at most its size.
                unsafe { std::slice::from_raw_parts(locked.bitstreamBufferPtr.cast::<u8>(), size) }
                    .to_vec()
            } else {
                Vec::new()
            };
            eprintln!(
                "frame {n} idr {} submit {submit}us {}: lock call {call}us status {status} hw {} \
                 size {} (0x{:x}) type {} ts {} head {head:02x?}",
                (n / 3) % 2 == 0,
                [
                    "doNotWait at once",
                    "doNotWait after 40 ms",
                    "waiting after 40 ms"
                ][mode as usize],
                locked.hwEncodeStatus,
                locked.bitstreamSizeInBytes,
                locked.bitstreamSizeInBytes,
                locked.pictureType,
                locked.outputTimeStamp
            );
            if status == ffi::NV_ENC_SUCCESS {
                // SAFETY: the buffer just locked.
                unsafe { unlock(session.encoder, handle) };
            }
            // Locked, as the session's own locks record it, so that the
            // next picture may be submitted into it.
            session.submitted.borrow_mut().locked(handle);
        }
        encoder.pending.clear();
        Ok(())
    }

    /// A lock past its deadline, here one far shorter than a 4K encode,
    /// fails its picture and the pictures after it as stalled, and each
    /// later call at once; the session, once dropped, is kept until its lock
    /// thread has finished and destroyed it (`nvenc::locks`).
    #[test]
    #[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
    fn a_lock_past_its_deadline_stalls_the_session_until_nvenc_is_done() -> Result<(), Error> {
        use std::sync::atomic::Ordering;
        use std::time::Duration;

        use crate::core::runtime::{Runtime, StdRuntime};

        use crate::nvidia::cuda::GpuSelector;
        use crate::nvidia::wait::tests::{KEPT_EVER, WAIT, within_5_s};

        let gpu = Arc::new(Gpu::open(&GpuSelector::First)?);
        let params = EncodeParams {
            width: 3840,
            height: 2160,
            b_frames: 2,
            coding_order: false,
            ..params(Profile::HevcMain)
        };
        let mut encoder = NvencEncoder::new(Arc::clone(&gpu), &params)?;
        let frames: Vec<_> = (0..3).map(|n| noise(&params, n)).collect();
        let encode = |encoder: &mut NvencEncoder, n: u64| {
            let (luma, chroma, row) = &frames[usize::try_from(n % 3).unwrap_or(0)];
            encoder.encode(&RawFrame {
                luma: (luma, *row),
                chroma: (chroma, *row),
                index: n,
                force_idr: n == 0,
            })
        };
        let names = |bitstreams: &[Bitstream]| -> Vec<String> {
            bitstreams
                .iter()
                .map(|b| match b {
                    Ok(packet) => format!("packet of frame {}", packet.index),
                    Err(e) => e.to_string(),
                })
                .collect()
        };
        // The IDR picture comes out at once; NVENC holds the next two for B
        // pictures, then all three come out.
        let mut out = Vec::new();
        for n in 0..4 {
            out.extend(encode(&mut encoder, n)?);
        }
        assert!(
            out.len() == 4 && out.iter().all(Result::is_ok),
            "{:?}",
            names(&out)
        );
        WAIT.set(Some(Duration::from_micros(100)));
        let kept = KEPT_EVER.load(Ordering::SeqCst);
        let mut out = Vec::new();
        for n in 4..7 {
            out.extend(encode(&mut encoder, n)?);
        }
        let stalled = |b: &Bitstream| matches!(b, Err(Error::Stalled(_)));
        assert!(
            out.len() == 3 && out.iter().all(stalled),
            "{:?}",
            names(&out)
        );
        let start = StdRuntime.now();
        let later = encode(&mut encoder, 7);
        assert!(matches!(later, Err(Error::Stalled(_))), "{later:?}");
        assert!(StdRuntime.elapsed_since(start) < Duration::from_millis(5));
        WAIT.set(None);
        drop(encoder);
        assert_eq!(KEPT_EVER.load(Ordering::SeqCst), kept + 1);
        assert!(
            within_5_s(|| crate::nvidia::wait::kept() == 0),
            "the session is still kept"
        );
        Ok(())
    }

    /// The memory a frame is read from is held until NVENC is done with it, whoever else let go
    /// of it: with a frame late as its encoder drops, with one found late in the drop itself (a
    /// frame NVENC held for its B pictures, which the drop asks for), and with the session made
    /// again in a late one's place. It is let go of once the late session is destroyed.
    #[test]
    #[cfg(target_os = "linux")]
    #[ignore = "needs an NVIDIA GPU: run on the NVIDIA host"]
    fn a_late_frames_device_memory_is_held_until_nvenc_is_done() -> Result<(), Error> {
        use std::time::Duration;

        use crate::nvidia::cuda::GpuSelector;
        use crate::nvidia::external::tests::Exporter;
        use crate::nvidia::wait::tests::{WAIT, within_5_s};
        use crate::nvidia::wait::{kept, runtime};
        use crate::video_delay::{self, Point, Schedule};

        let gpu = Arc::new(Gpu::open(&GpuSelector::First)?);
        let exporter = Exporter::on(&gpu);
        let size = exporter.size;
        // Each with its B pictures, its last frame, which is late, and whether another session
        // takes its place.
        for (b_frames, last, again) in [(0, 0u32, false), (2, 1, false), (0, 0, true)] {
            let what = format!("{b_frames} B pictures, made again: {again}");
            let slow = Schedule::new().with(Point::EncodeWait, last, Duration::from_secs(1));
            let _slow = video_delay::install(slow, Arc::clone(runtime()));
            let params = EncodeParams {
                b_frames,
                ..params(Profile::H264High)
            };
            let mut encoder = NvencEncoder::new(Arc::clone(&gpu), &params)?;
            let input = ImportedBuffer::import(&gpu, exporter.fd(), size, 0, size, true)?;
            let input = Arc::new(input);
            let held = Arc::downgrade(&input);
            for n in 0..=last {
                if n == last {
                    WAIT.set(Some(Duration::from_millis(50)));
                }
                let out = encoder.encode_device(&DeviceFrame {
                    input: &input,
                    pitch: 768,
                    index: u64::from(n),
                    force_idr: false,
                })?;
                let expected = match (n == last, b_frames) {
                    (false, _) => matches!(out[..], [Ok(_)]),
                    (true, 0) => matches!(out[..], [Err(Error::Stalled(_))]),
                    (true, _) => out.is_empty(),
                };
                assert!(expected, "{what}: frame {n}: {out:?}");
            }
            drop(input);
            if again {
                WAIT.set(None);
                assert!(
                    within_5_s(|| encoder.session.late_work_done()),
                    "{what}: NVENC is not done with the frame"
                );
                encoder.renew()?;
            } else {
                drop(encoder);
                WAIT.set(None);
                assert_eq!(kept(), 1, "{what}: the late session is not kept");
                assert_eq!(
                    held.strong_count(),
                    1,
                    "{what}: the memory of a frame NVENC still has"
                );
            }
            assert!(
                within_5_s(|| kept() == 0),
                "{what}: the session is still kept"
            );
            assert_eq!(held.strong_count(), 0, "{what}: the memory is still held");
        }
        Ok(())
    }
}
