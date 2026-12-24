//! An H.264 stream whose every NAL unit the hardware's encoder writes, as Media Foundation's do,
//! read an access unit at a time and made the stream the guest gets ([`Stream`]):
//!
//! - **The parameter sets** go out with each IDR picture and nowhere else, whether the encoder
//!   writes them with it, with every picture, or once. The SPS is the encoder's, but its VUI is
//!   ours ([`Vui`]): the source's range and colours and the frame rate, as the settings give them,
//!   and that no frame waits for a later one, which the encoder's own may leave out.
//! - **One layer and two** go out alike, so that a stream of the one can go on in the other
//!   (`mediafoundation::Encoder::go_on_from`). An encoder of two temporal layers says two
//!   reference frames, that frame numbers may have gaps, and a `nal_ref_idc` for each layer, where
//!   the same one of one layer says neither and one `nal_ref_idc`. So the SPS always says the
//!   former, which a stream of one layer keeps to as well, and each reference has a `nal_ref_idc`
//!   of 1.
//! - **The slices** go out as they are but for that; access unit delimiters, SEI and filler are
//!   left out.
//! - **Frames in coding order** ([`EncoderSettings::coding_order`]) come to the encoder as any
//!   others do, and its headers say nothing of their places or that they lie in the order they are
//!   coded. So each picture's place in display order goes into its slices' headers, as a
//!   `pic_order_cnt_lsb` in place of the encoder's order counts, whichever type they were of, and
//!   the SPS says so, and that one frame may come out of display order. The counts are as wide as
//!   leaves the slice data at the bit of its byte it was at, so that it is copied and not coded
//!   again ([`Counts`]).
//! - **What is refused** is a stream the guest could not decode as it is told of it: a parameter
//!   set that changed between IDR pictures, as the guest has the ones of the last IDR picture; a
//!   slice with no parameter sets before it; an access unit of no slice; and a B slice, as the VUI
//!   says no frame waits.
//! - **What a picture came out as** ([`Picture`]) is read from its slices, not taken from the
//!   encoder's word: whether it is an IDR picture, whether others may predict from it, and its QP.

use std::ops::Range;
use std::sync::Arc;

use super::EncoderSettings;
use super::bits::BitWriter;
use super::encoder::timing;
use super::h264::{Vui, write_vui};
use super::nal::{START_CODE, escape};
use crate::codec::h264::Error;
use crate::codec::h264::bits::{BitReader, Unescape};
use crate::codec::h264::nal::{AnnexB, NalUnit, nal_type};
use crate::codec::h264::pps::Pps;
use crate::codec::h264::slice::{SliceHeader, SliceType};
use crate::codec::h264::sps::Sps;

/// Why an access unit the encoder wrote is refused (module doc).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refused {
    /// A NAL unit does not read.
    Unread(Error),
    /// A parameter set changed since the last IDR picture's, named.
    Changed(&'static str),
    /// It holds no slice.
    NoSlice,
    /// It holds a B slice.
    Reordered,
}

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unread(why) => write!(f, "an access unit that does not read: {why:?}"),
            Self::Changed(set) => write!(f, "a {set} changed between IDR pictures"),
            Self::NoSlice => f.write_str("an access unit of no slice"),
            Self::Reordered => f.write_str("a B slice"),
        }
    }
}

impl std::error::Error for Refused {}

impl From<Error> for Refused {
    fn from(why: Error) -> Self {
        Self::Unread(why)
    }
}

/// What a picture came out as, by its slices (module doc).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Picture {
    /// An IDR picture, its parameter sets before it.
    pub idr: bool,
    /// Whether others may predict from it (`nal_ref_idc`).
    pub reference: bool,
    /// Its first slice's QP (`SliceQPY`, 7-30).
    pub qp: i32,
}

/// A parameter set as the encoder wrote it, and what it says.
struct Set<T> {
    unit: Vec<u8>,
    read: Arc<T>,
}

/// One encoder's stream (module doc).
pub struct Stream {
    vui: Vui,
    /// Whether frames come in coding order (module doc).
    coding_order: bool,
    /// In coding order: how the counts are written under the SPS and PPS in force, and the last
    /// IDR picture's place.
    counts: Option<Counts>,
    key_place: u64,
    sps: Option<Set<Sps>>,
    pps: Option<Set<Pps>>,
}

impl Stream {
    /// A stream of `settings`, whose range, colours, sample aspect ratio and frame rate its SPS
    /// goes out with, before its first access unit.
    pub fn new(settings: &EncoderSettings) -> Self {
        Self {
            vui: Vui {
                sample_aspect_ratio: settings.sample_aspect_ratio,
                full_range: settings.full_range,
                colour: settings.colour,
                timing: timing(settings.frame_rate, 2),
                max_num_reorder_frames: u32::from(settings.coding_order),
                max_dec_frame_buffering: 0,
            },
            coding_order: settings.coding_order,
            counts: None,
            key_place: 0,
            sps: None,
            pps: None,
        }
    }

    /// The SPS in force; none before the first IDR picture.
    pub fn sps(&self) -> Option<&Sps> {
        self.sps.as_ref().map(|set| &*set.read)
    }

    /// Reads `written`, one access unit in Annex B as the encoder gave it, and adds it to `out` as
    /// the guest gets it (module doc), the picture's place in display order `place`, which is read
    /// in coding order alone. Of a refused one nothing is added.
    pub fn take(
        &mut self,
        written: &[u8],
        place: u64,
        out: &mut Vec<u8>,
    ) -> Result<Picture, Refused> {
        let mut picture: Option<Picture> = None;
        let mut slices: Vec<(&[u8], Range<usize>)> = Vec::new();
        let (mut sps, mut pps) = (None, None);
        for unit in AnnexB::new(written) {
            let nal = NalUnit::new(unit)?;
            match nal.unit_type() {
                nal_type::SPS => sps = Some(unit),
                nal_type::PPS => pps = Some(unit),
                nal_type::SLICE | nal_type::IDR => {
                    if picture.is_none() {
                        let idr = nal.unit_type() == nal_type::IDR;
                        self.sets(idr, sps, pps)?;
                    }
                    let (said, order) = self.picture(nal)?;
                    picture.get_or_insert(said);
                    slices.push((unit, order));
                }
                _ => {}
            }
        }
        let picture = picture.ok_or(Refused::NoSlice)?;
        if picture.idr {
            let (Some(sps), Some(pps)) = (&self.sps, &self.pps) else {
                return Err(Error::MissingSps(0).into());
            };
            self.key_place = place;
            self.counts = (self.coding_order).then(|| Counts::of(&sps.read, &pps.read));
            push(out, &with_ours(&sps.unit, &self.vui, self.counts)?);
            push(out, &pps.unit);
        }
        let before = out.len();
        for (slice, order) in slices {
            if let Some(counts) = self.counts {
                // A picture before its IDR picture has no count: it comes out with it.
                let place = place.saturating_sub(self.key_place);
                match counts.write(slice, &order, place) {
                    Ok(slice) => push(out, &slice),
                    Err(why) => {
                        out.truncate(before);
                        return Err(why.into());
                    }
                }
            } else {
                push(out, slice);
            }
        }
        Ok(picture)
    }

    /// Takes the parameter sets an access unit holds before its first slice: a new sequence's on
    /// an IDR picture (`idr`); on any other, the ones in force again, or refused.
    fn sets(&mut self, idr: bool, sps: Option<&[u8]>, pps: Option<&[u8]>) -> Result<(), Refused> {
        if !idr {
            let changed = |held: Option<&[u8]>, unit: Option<&[u8]>| {
                unit.is_some_and(|unit| held != Some(unit))
            };
            if changed(self.sps.as_ref().map(|set| &*set.unit), sps) {
                return Err(Refused::Changed("sequence parameter set"));
            }
            if changed(self.pps.as_ref().map(|set| &*set.unit), pps) {
                return Err(Refused::Changed("picture parameter set"));
            }
            return Ok(());
        }
        if let Some(unit) = sps {
            self.sps = Some(Set {
                unit: unit.to_vec(),
                read: Arc::new(Sps::parse(unit)?),
            });
        }
        if let Some(unit) = pps {
            let of = |id| self.sps_of(id);
            self.pps = Some(Set {
                unit: unit.to_vec(),
                read: Arc::new(Pps::parse(unit, of)?),
            });
        }
        Ok(())
    }

    fn sps_of(&self, id: u8) -> Option<Arc<Sps>> {
        let sps = &self.sps.as_ref()?.read;
        (sps.seq_parameter_set_id == id).then(|| Arc::clone(sps))
    }

    /// What `slice` says of its picture, and where its order counts lie ([`SliceHeader::order`]).
    fn picture(&self, slice: NalUnit<'_>) -> Result<(Picture, Range<usize>), Refused> {
        let pps_of = |id| {
            let pps = &self.pps.as_ref()?.read;
            (pps.pic_parameter_set_id == id).then(|| Arc::clone(pps))
        };
        let header = SliceHeader::parse(slice, pps_of, |id| self.sps_of(id))?;
        if header.slice_type == SliceType::B {
            return Err(Refused::Reordered);
        }
        // Two bytes and a small constant: their sum never saturates.
        let qp = i32::from(header.pps.pic_init_qp_minus26)
            .saturating_add(i32::from(header.slice_qp_delta))
            .saturating_add(26);
        let picture = Picture {
            idr: header.idr,
            reference: header.nal_ref_idc != 0,
            qp,
        };
        Ok((picture, header.order))
    }
}

/// The order counts written in place of an encoder's (module doc).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Counts {
    /// The bits of `pic_order_cnt_lsb`, 9 to 16.
    width: u8,
    /// Whether a `delta_pic_order_cnt_bottom` follows it, 0 for a frame's two fields shown at once.
    bottom: bool,
}

impl Counts {
    /// The widest that a slice of `sps` and `pps` takes in place of the encoder's own in whole
    /// bytes, each of the encoder's deltas being 0, a bit.
    fn of(sps: &Sps, pps: &Pps) -> Self {
        let bottom = pps.bottom_field_pic_order_in_frame_present_flag;
        let delta = u8::from(bottom);
        let theirs = match sps.pic_order_cnt_type {
            0 => (sps.log2_max_pic_order_cnt_lsb_minus4)
                .saturating_add(4)
                .saturating_add(delta),
            1 if !sps.delta_pic_order_always_zero_flag => delta.saturating_add(1),
            _ => 0,
        };
        // 16 bits and the delta, less as many as make the change whole bytes.
        let less = delta.wrapping_sub(theirs) % 8;
        Self {
            width: 16u8.saturating_sub(less),
            bottom,
        }
    }

    /// The slice unit `unit`, its order counts at `order`, as the picture `place` places after its
    /// IDR picture's.
    fn write(self, unit: &[u8], order: &Range<usize>, place: u64) -> Result<Vec<u8>, Error> {
        let mut from = BitReader::new(unit);
        let mut to = BitWriter::new();
        let header = from.u8(8)?;
        for _ in 8..order.start {
            to.bit(from.bit()?);
        }
        // A frame's count is twice its place (`super::encoder`), of which these are the last bits.
        to.bits(u32::from(self.width), place.wrapping_mul(2));
        if self.bottom {
            to.se(0); // delta_pic_order_cnt_bottom
        }
        for _ in order.clone() {
            from.bit()?;
        }
        while !from.byte_aligned() {
            to.bit(from.bit()?);
        }
        if !to.byte_aligned() {
            return Err(Error::Unsupported("order counts of another width"));
        }
        let mut written = to.into_bytes();
        written.extend(Unescape::new(unit).skip(from.position() / 8));
        // cabac_zero_words, which only fill the picture's bytes (7.4.2.10).
        while written.last() == Some(&0) {
            written.pop();
        }
        Ok(escape(&[header], &written))
    }
}

/// Adds `unit` to an Annex B stream, its `nal_ref_idc` 1 where it is not 0.
fn push(out: &mut Vec<u8>, unit: &[u8]) {
    out.extend_from_slice(&START_CODE);
    if let Some((&header, rest)) = unit.split_first() {
        let reference = if header & 0x60 == 0 { 0 } else { 0x20 };
        out.push((header & !0x60) | reference);
        out.extend_from_slice(rest);
    }
}

/// The reference frames of a stream of two layers.
const REFERENCES: u8 = 2;

/// The SPS unit `unit` with the references of two layers, `counts` where it is given, and `vui` for
/// its VUI, whose DPB holds the frames the SPS references.
fn with_ours(unit: &[u8], vui: &Vui, counts: Option<Counts>) -> Result<Vec<u8>, Error> {
    let (sps, places) = Sps::parse_places(unit)?;
    let references = sps.max_num_ref_frames.max(REFERENCES);
    let mut from = BitReader::new(unit);
    let mut to = BitWriter::new();
    let header = from.u8(8)?;
    for _ in 8..places.order.start {
        to.bit(from.bit()?);
    }
    for _ in places.order {
        let bit = from.bit()?;
        if counts.is_none() {
            to.bit(bit);
        }
    }
    if let Some(counts) = counts {
        to.ue(0); // pic_order_cnt_type
        to.ue(u32::from(counts.width).saturating_sub(4)); // log2_max_pic_order_cnt_lsb_minus4
    }
    to.ue(u32::from(references));
    to.flag(true); // gaps_in_frame_num_value_allowed_flag
    for _ in places.references.clone() {
        from.bit()?;
    }
    for _ in places.references.end..places.vui {
        to.bit(from.bit()?);
    }
    to.flag(true); // vui_parameters_present_flag
    let vui = Vui {
        max_dec_frame_buffering: u32::from(references),
        ..vui.clone()
    };
    write_vui(&mut to, &vui);
    to.trailing_bits();
    Ok(escape(&[header], &to.into_bytes()))
}

#[cfg(test)]
mod tests;
