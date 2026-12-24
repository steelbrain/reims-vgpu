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
//! - **What is refused** is a stream the guest could not decode as it is told of it: a parameter
//!   set that changed between IDR pictures, as the guest has the ones of the last IDR picture; a
//!   slice with no parameter sets before it; an access unit of no slice; and a B slice, as the VUI
//!   says no frame waits.
//! - **What a picture came out as** ([`Picture`]) is read from its slices, not taken from the
//!   encoder's word: whether it is an IDR picture, whether others may predict from it, and its QP.

use std::sync::Arc;

use super::EncoderSettings;
use super::bits::BitWriter;
use super::encoder::timing;
use super::h264::{Vui, write_vui};
use super::nal::{START_CODE, escape};
use crate::codec::h264::Error;
use crate::codec::h264::bits::BitReader;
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
                max_num_reorder_frames: 0,
                max_dec_frame_buffering: 0,
            },
            sps: None,
            pps: None,
        }
    }

    /// The SPS in force; none before the first IDR picture.
    pub fn sps(&self) -> Option<&Sps> {
        self.sps.as_ref().map(|set| &*set.read)
    }

    /// Reads `written`, one access unit in Annex B as the encoder gave it, and adds it to `out` as
    /// the guest gets it (module doc). Of a refused one nothing is added.
    pub fn take(&mut self, written: &[u8], out: &mut Vec<u8>) -> Result<Picture, Refused> {
        let mut picture: Option<Picture> = None;
        let mut slices: Vec<&[u8]> = Vec::new();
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
                        picture = Some(self.picture(nal)?);
                    } else {
                        self.picture(nal)?;
                    }
                    slices.push(unit);
                }
                _ => {}
            }
        }
        let picture = picture.ok_or(Refused::NoSlice)?;
        if picture.idr {
            let (Some(sps), Some(pps)) = (&self.sps, &self.pps) else {
                return Err(Error::MissingSps(0).into());
            };
            push(out, &with_vui(&sps.unit, &self.vui)?);
            push(out, &pps.unit);
        }
        for slice in slices {
            push(out, slice);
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

    /// What `slice` says of its picture.
    fn picture(&self, slice: NalUnit<'_>) -> Result<Picture, Refused> {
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
        Ok(Picture {
            idr: header.idr,
            reference: header.nal_ref_idc != 0,
            qp,
        })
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

/// The SPS unit `unit` with the references of two layers and `vui` for its VUI, whose DPB holds
/// the frames the SPS references.
fn with_vui(unit: &[u8], vui: &Vui) -> Result<Vec<u8>, Error> {
    let (sps, places) = Sps::parse_places(unit)?;
    let references = sps.max_num_ref_frames.max(REFERENCES);
    let mut from = BitReader::new(unit);
    let mut to = BitWriter::new();
    let header = from.u8(8)?;
    for _ in 8..places.references.start {
        to.bit(from.bit()?);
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
