//! What makes a decoder's state again in another process: the parameter sets and the access units
//! its next pictures may predict from, kept as the decoder is handed them ([`KeptStream`]).
//!
//! A decoder's state is its reference pictures, which lie in surfaces of the hardware's, and what
//! the codec counts between pictures. Both follow from the stream, so a decoder of its own that is
//! handed the same access units again holds the same, bit for bit, whatever the driver.
//!
//! **From where.** An IDR picture, and HEVC's BLA picture, let go of everything before them, so
//! the units kept start at the last one. A CRA picture's leading pictures may still predict from
//! what came before it, so the units kept start at the random access picture before a CRA picture.
//! A decoder that starts there skips that one's leading pictures, which nothing needs: a CRA
//! picture's reference picture set, which holds all its leading pictures predict from of what came
//! before it, has no picture before the last random access picture in decoding or output order
//! (H.265 8.3.2). An AV1 key frame shown at once and a VP9 key frame refresh every reference slot
//! and reset what is carried from frame to frame (AV1 7.20 and 7.21, VP9 8.4.2 and 8.10), so the
//! units kept start at the last sample whose first frame is one. An AV1 key frame shown later
//! refreshes the slots only then, and the frames between may predict from older ones, so it starts
//! nothing over.
//!
//! **Parameter sets** outlive the pictures they came with: the sets of the units let go of are
//! kept, the last of each kind and id, and handed over first, sequence sets before picture sets.
//! HEVC's video parameter sets are not kept, as the decoder reads nothing of them. AV1's one set is
//! its sequence header, which an OBU carries; VP9 has none.
//!
//! **Bounded.** Past a limit of bytes the units are let go of, and the stream is not kept again
//! until its next random access picture: a stream that starts once and goes on for hours is not
//! made again.

use super::av1::obu::{self, obus};
use super::h264::bits::BitReader;
use super::h264::nal::{AnnexB, NalUnit as H264Unit, nal_type as h264_type};
use super::h264::sps::Sps as H264Sps;
use super::hevc::nal::{NalUnit as HevcUnit, is_bla, is_idr, is_irap, nal_type as hevc_type};
use super::hevc::sps::Sps as HevcSps;
use super::vp9::superframe;

/// The most bytes of a session's stream kept for a save: two groups of pictures of 5 s each at
/// 50 Mbit/s, past what a 4K stream of a site or a phone's camera takes.
pub const KEPT_MOST: usize = 64 << 20;

/// What a unit kept costs beside its bytes, so that a stream of tiny ones is bounded too.
const UNIT_COST: usize = 64;

/// A codec whose streams are kept: H.264's and HEVC's in Annex B form, AV1's and VP9's samples
/// whole.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeptCodec {
    /// H.264.
    H264,
    /// HEVC.
    Hevc,
    /// AV1: temporal units in the low overhead bitstream format.
    Av1,
    /// VP9: frames and superframes.
    Vp9,
}

/// What a decoder was handed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KeptUnit {
    /// Parameter sets, which make no picture.
    Sets(Box<[u8]>),
    /// An access unit.
    Picture(Box<[u8]>),
}

impl KeptUnit {
    fn bytes(&self) -> &[u8] {
        match self {
            Self::Sets(bytes) | Self::Picture(bytes) => bytes,
        }
    }
}

/// How an access unit starts the stream over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Start {
    /// No picture after it predicts from one before it.
    Alone,
    /// Its leading pictures may.
    Open,
}

/// The units from one random access picture, or from the stream's first unit, to the next.
#[derive(Debug, Default)]
struct Run {
    units: Vec<KeptUnit>,
    /// The first of them needs nothing before it.
    alone: bool,
}

/// A parameter set kept past its units.
#[derive(Debug)]
struct KeptSet {
    /// Whether it is a picture parameter set, which goes after the sequence's.
    picture: bool,
    id: u8,
    /// The NAL unit, without its start code, or the sequence header OBU's payload.
    unit: Box<[u8]>,
}

/// The units a decoder was handed that its next pictures may need (the module's docs).
#[derive(Debug)]
pub struct KeptStream {
    codec: KeptCodec,
    limit: usize,
    /// The sets of the units let go of.
    sets: Vec<KeptSet>,
    /// The run before a CRA picture's.
    before: Option<Run>,
    now: Run,
    /// The bytes held, with each unit's cost.
    held: usize,
    /// The units went past the limit, and none is kept until the next random access picture.
    lost: bool,
}

impl KeptStream {
    /// A stream of `codec` with nothing handed over yet, which holds at most `limit` bytes.
    pub fn new(codec: KeptCodec, limit: usize) -> Self {
        let now = Run {
            units: Vec::new(),
            alone: true,
        };
        Self {
            codec,
            limit,
            sets: Vec::new(),
            before: None,
            now,
            held: 0,
            lost: false,
        }
    }

    /// The decoder took `sets`, parameter sets handed over apart from an access unit.
    pub fn took_sets(&mut self, sets: &[u8]) {
        if self.lost {
            self.keep_sets(sets);
        } else {
            self.push(KeptUnit::Sets(sets.into()));
        }
    }

    /// The decoder was handed the access unit `au`, whether or not its picture decoded.
    pub fn took(&mut self, au: &[u8]) {
        match self.start(au) {
            Some(Start::Alone) => {
                let gone = self.before.take();
                self.let_go(gone);
                let gone = std::mem::take(&mut self.now);
                self.let_go(Some(gone));
                self.now.alone = true;
                self.lost = false;
            }
            Some(Start::Open) => {
                let gone = self.before.take();
                self.let_go(gone);
                let run = std::mem::take(&mut self.now);
                if !self.lost {
                    self.before = Some(run);
                }
                self.lost = false;
            }
            None => {}
        }
        if self.lost {
            self.keep_sets(au);
        } else {
            self.push(KeptUnit::Picture(au.into()));
        }
    }

    /// Whether a decoder handed `au` needs nothing of what came before it but the parameter sets.
    pub fn starts_alone(&self, au: &[u8]) -> bool {
        self.start(au) == Some(Start::Alone)
    }

    /// Whether the units make the decoder's state again: false past the limit, and between a CRA
    /// picture and the next random access picture where what came before the first went past it.
    pub fn is_whole(&self) -> bool {
        !self.lost && (self.now.alone || self.before.is_some())
    }

    /// The parameter sets of the units let go of, in Annex B form, or AV1's as an OBU: empty where
    /// there are none.
    pub fn sets(&self) -> Vec<u8> {
        let of = |picture| self.sets.iter().filter(move |set| set.picture == picture);
        let mut sets = Vec::new();
        for set in of(false).chain(of(true)) {
            match self.codec {
                KeptCodec::H264 | KeptCodec::Hevc => {
                    sets.extend_from_slice(&[0, 0, 0, 1]);
                    sets.extend_from_slice(&set.unit);
                }
                KeptCodec::Av1 | KeptCodec::Vp9 => {
                    sets.extend(obu::sequence_header_obu(&set.unit));
                }
            }
        }
        sets
    }

    /// Every parameter set in force, those of the units among them, as [`Self::sets`] gives them:
    /// what a decoder needs before an access unit that starts alone ([`Self::starts_alone`]).
    pub fn sets_in_force(&self) -> Vec<u8> {
        let mut all = Self::new(self.codec, self.limit);
        all.keep_sets(&self.sets());
        for unit in self.units() {
            all.keep_sets(unit.bytes());
        }
        all.sets()
    }

    /// The units, in the order they were handed over, after [`Self::sets`].
    pub fn units(&self) -> impl Iterator<Item = &KeptUnit> {
        let before = self.before.iter().flat_map(|run| &run.units);
        before.chain(&self.now.units)
    }

    /// The sets and the units as bytes, which [`Self::read`] reads; `None` where they do not make
    /// the state again ([`Self::is_whole`]).
    pub fn write(&self) -> Option<Vec<u8>> {
        if !self.is_whole() {
            return None;
        }
        let mut bytes = Vec::with_capacity(self.held);
        let mut put = |picture: bool, unit: &[u8]| {
            let length = u32::try_from(unit.len()).ok()?;
            bytes.push(u8::from(picture));
            bytes.extend_from_slice(&length.to_le_bytes());
            bytes.extend_from_slice(unit);
            Some(())
        };
        let sets = self.sets();
        if !sets.is_empty() {
            put(false, &sets)?;
        }
        for kept in self.units() {
            put(matches!(kept, KeptUnit::Picture(_)), kept.bytes())?;
        }
        Some(bytes)
    }

    /// The stream [`Self::write`] wrote as `bytes`; `None` where they are no such bytes, or hold
    /// more than `limit`.
    pub fn read(codec: KeptCodec, limit: usize, mut bytes: &[u8]) -> Option<Self> {
        let mut stream = Self::new(codec, limit);
        while let Some((&kind, rest)) = bytes.split_first() {
            let (length, rest) = rest.split_first_chunk::<4>()?;
            let length = usize::try_from(u32::from_le_bytes(*length)).ok()?;
            let (unit, rest) = rest.split_at_checked(length)?;
            match kind {
                0 => stream.took_sets(unit),
                1 => stream.took(unit),
                _ => return None,
            }
            bytes = rest;
        }
        stream.is_whole().then_some(stream)
    }

    /// Holds `unit`, or lets go of them all where it takes them past the limit.
    fn push(&mut self, unit: KeptUnit) {
        self.held = (self.held)
            .saturating_add(unit.bytes().len())
            .saturating_add(UNIT_COST);
        self.now.units.push(unit);
        if self.held > self.limit {
            let gone = self.before.take();
            self.let_go(gone);
            let gone = std::mem::take(&mut self.now);
            self.let_go(Some(gone));
            self.lost = true;
        }
    }

    /// Lets go of `run`'s units, keeping their parameter sets.
    fn let_go(&mut self, run: Option<Run>) {
        for unit in run.into_iter().flat_map(|run| run.units) {
            self.held = (self.held)
                .saturating_sub(unit.bytes().len())
                .saturating_sub(UNIT_COST);
            self.keep_sets(unit.bytes());
        }
    }

    /// Keeps `units`' parameter sets, each in place of the last of its kind and id. One that does
    /// not parse, which the decoder refused too, is not kept.
    fn keep_sets(&mut self, units: &[u8]) {
        match self.codec {
            KeptCodec::H264 | KeptCodec::Hevc => {
                for unit in AnnexB::new(units) {
                    if let Some((picture, id)) = self.set_of(unit) {
                        self.keep_set(picture, id, unit);
                    }
                }
            }
            KeptCodec::Av1 => {
                for obu in obus(units).map_while(Result::ok) {
                    if obu.obu_type == obu::SEQUENCE_HEADER {
                        self.keep_set(false, 0, obu.payload);
                    }
                }
            }
            KeptCodec::Vp9 => {}
        }
    }

    /// Keeps `unit` in place of the set of its kind and `id`.
    fn keep_set(&mut self, picture: bool, id: u8, unit: &[u8]) {
        let same = |set: &&mut KeptSet| (set.picture, set.id) == (picture, id);
        let was = match self.sets.iter_mut().find(same) {
            Some(set) if *set.unit == *unit => return,
            Some(set) => std::mem::replace(&mut set.unit, unit.into()).len(),
            None => {
                let unit = unit.into();
                self.sets.push(KeptSet { picture, id, unit });
                0
            }
        };
        self.held = self.held.saturating_sub(was).saturating_add(unit.len());
    }

    /// Whether `unit` is a picture parameter set or a sequence one, and its id; `None` where it is
    /// neither, or does not read.
    fn set_of(&self, unit: &[u8]) -> Option<(bool, u8)> {
        match self.codec {
            KeptCodec::H264 => match H264Unit::new(unit).ok()?.unit_type() {
                h264_type::SPS => Some((false, H264Sps::parse(unit).ok()?.seq_parameter_set_id)),
                h264_type::PPS => Some((true, first_ue(unit, 8)?)),
                _ => None,
            },
            KeptCodec::Hevc => {
                let nal = HevcUnit::new(unit).ok()?;
                match nal.unit_type() {
                    _ if nal.layer_id() != 0 => None,
                    hevc_type::SPS => {
                        Some((false, HevcSps::parse(unit).ok()?.sps_seq_parameter_set_id))
                    }
                    hevc_type::PPS => Some((true, first_ue(unit, 16)?)),
                    _ => None,
                }
            }
            KeptCodec::Av1 | KeptCodec::Vp9 => None,
        }
    }

    /// How `au` starts the stream over, by its first slice or frame; `None` where it does not.
    fn start(&self, au: &[u8]) -> Option<Start> {
        match self.codec {
            KeptCodec::H264 => {
                AnnexB::new(au).find_map(|unit| match H264Unit::new(unit).ok()?.unit_type() {
                    h264_type::IDR => Some(Some(Start::Alone)),
                    h264_type::SLICE => Some(None),
                    _ => None,
                })?
            }
            KeptCodec::Hevc => AnnexB::new(au).find_map(|unit| {
                let nal = HevcUnit::new(unit).ok()?;
                let kind = nal.unit_type();
                (nal.layer_id() == 0 && nal.is_vcl()).then(|| {
                    let alone = is_idr(kind) || is_bla(kind);
                    let start = if alone { Start::Alone } else { Start::Open };
                    is_irap(kind).then_some(start)
                })
            })?,
            KeptCodec::Av1 => av1_starts_alone(au).then_some(Start::Alone),
            KeptCodec::Vp9 => vp9_starts_alone(au).then_some(Start::Alone),
        }
    }
}

/// Whether the first frame of the temporal unit `sample` is a key frame shown at once
/// (`show_existing_frame` 0, `frame_type` `KEY_FRAME` and `show_frame` 1, the first four bits of
/// its header, AV1 5.9.2). A still picture's reduced header has none of the three, and every frame
/// of such a stream is a key frame shown at once: one read here as another frame only keeps more.
fn av1_starts_alone(sample: &[u8]) -> bool {
    let mut obus = obus(sample).map_while(Result::ok);
    let frame = obus.find(|obu| matches!(obu.obu_type, obu::FRAME | obu::FRAME_HEADER));
    let first = frame.and_then(|frame| frame.payload.first().copied());
    first.is_some_and(|bits| bits >> 4 == 0b0001)
}

/// Whether the first frame of `sample`, a frame or a superframe, is a key frame: `frame_marker` 2,
/// two bits of the profile and, for profile 3, a reserved bit, then `show_existing_frame` 0 and
/// `frame_type` `KEY_FRAME` (VP9 6.2).
fn vp9_starts_alone(sample: &[u8]) -> bool {
    let frames = superframe::frames(sample).ok();
    let first = frames.and_then(|frames| frames.first()?.first().copied());
    first.is_some_and(|bits| {
        let at = if (bits >> 4) & 0b11 == 0b11 { 1 } else { 2 };
        bits >> 6 == 0b10 && (bits >> at) & 0b11 == 0
    })
}

/// The `ue(v)` of `unit` after its first `header` bits, a set's id.
fn first_ue(unit: &[u8], header: u32) -> Option<u8> {
    let mut reader: BitReader<'_> = BitReader::new(unit);
    reader.skip(header).ok()?;
    u8::try_from(reader.ue().ok()?).ok()
}
