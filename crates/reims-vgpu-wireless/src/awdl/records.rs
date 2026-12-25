//! The records of the device's AWDL request and event rings ([`crate::station::wire`]): a request
//! read, with every length and value the guest wrote checked, and an event written.

use std::mem::{offset_of, size_of};

use reims_vgpu_awdl::Address;
use reims_vgpu_awdl::clock::SLOT;
use reims_vgpu_awdl::election::Standing;
use reims_vgpu_awdl::end::{Outcome, Time, When};
use reims_vgpu_awdl::sequence::{SLOTS, Slots};

use crate::station::wire::*;

/// The numbers of slots (the wire's windows), after which they come round.
const SLOT_NUMBERS: u32 = 16384;

/// One of the guest's requests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Request {
    /// AWDL on for a guest at this address, or off.
    Power(Option<Address>),
    /// Whose time to follow, and what the frames say of the election.
    Role(Standing),
    /// The channel the guest would be on in each window, 0 for none. The radio may be elsewhere,
    /// and the clock says so.
    Wish([u8; SLOTS]),
    /// One the guest may hear of again by its id.
    Asked {
        /// The guest's number for it.
        id: u32,
        asked: Asked,
    },
}

/// What a request with an id asks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Asked {
    /// The periodic frame.
    Template { period: u32, elements: Vec<u8> },
    /// The frame sent in some slots of each round.
    Repeat {
        offset: u32,
        slots: Slots,
        elements: Vec<u8>,
    },
    /// One frame.
    Send {
        to: Address,
        kind: u8,
        when: When,
        within: u32,
        elements: Vec<u8>,
    },
}

/// Where AWDL is, as the guest is told.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum State {
    On,
    Off,
    Busy,
    Refused,
}

/// What is told of a frame that was heard, beside its body.
pub(super) struct Heard {
    pub at: u64,
    pub exact: bool,
    pub signal: Option<i8>,
    pub channel: u8,
    pub from: Address,
    pub again: bool,
}

/// The `N` bytes at `at` of a record that has them.
fn at<const N: usize>(record: &[u8], at: usize) -> Option<[u8; N]> {
    record.get(at..)?.first_chunk().copied()
}

fn word(record: &[u8], offset: usize) -> Option<u32> {
    at(record, offset).map(u32::from_le_bytes)
}

/// The elements behind a request's `size` bytes, `most` of them at most.
fn elements(record: &[u8], size: usize, most: u32) -> Option<Vec<u8>> {
    let elements = record.get(size..)?;
    (elements.len() <= most as usize).then(|| elements.to_vec())
}

/// The request `record` holds; None for a malformed one.
pub(super) fn read(record: &[u8]) -> Option<Request> {
    let kind = word(record, offset_of!(RwlHeader, kind))?;
    let length = word(record, offset_of!(RwlHeader, length))? as usize;
    let id = word(record, offset_of!(RwlHeader, id))?;
    if length < size_of::<RwlHeader>() {
        return None;
    }
    let record = record.get(..length)?;
    let one = |at_: usize| at(record, at_).map(Address);
    let asked = match kind {
        RWL_AWDL_REQUEST_POWER => {
            let address = one(offset_of!(RwlAwdlPower, address))?;
            return match word(record, offset_of!(RwlAwdlPower, on))? {
                0 => Some(Request::Power(None)),
                _ if address.is_one_node() => Some(Request::Power(Some(address))),
                _ => None,
            };
        }
        RWL_AWDL_REQUEST_ROLE => {
            let master = one(offset_of!(RwlAwdlRole, master))?;
            let [far] = at(record, offset_of!(RwlAwdlRole, depth))?;
            let [flags] = at(record, offset_of!(RwlAwdlRole, flags))?;
            let role = word(record, offset_of!(RwlAwdlRole, role))?;
            let known = matches!(role, RWL_AWDL_MASTER | RWL_AWDL_SLAVE);
            return (known && master.is_one_node()).then_some(Request::Role(Standing {
                master,
                top: one(offset_of!(RwlAwdlRole, top))?,
                top_metric: word(record, offset_of!(RwlAwdlRole, top_metric))?,
                metric: word(record, offset_of!(RwlAwdlRole, metric))?,
                number: at(record, offset_of!(RwlAwdlRole, election)).map(u16::from_le_bytes)?,
                far,
                flags,
            }));
        }
        RWL_AWDL_REQUEST_TEMPLATE => Asked::Template {
            period: word(record, offset_of!(RwlAwdlTemplate, period))?,
            elements: elements(record, size_of::<RwlAwdlTemplate>(), RWL_AWDL_TEMPLATE_MAX)?,
        },
        RWL_AWDL_REQUEST_REPEAT => Asked::Repeat {
            offset: word(record, offset_of!(RwlAwdlRepeat, offset))?,
            // The sixteen low bits are the windows of a round.
            slots: Slots(word(record, offset_of!(RwlAwdlRepeat, windows))? as u16),
            elements: elements(record, size_of::<RwlAwdlRepeat>(), RWL_AWDL_RECORDS_MAX)?,
        },
        RWL_AWDL_REQUEST_SEND => {
            let [kind] = at(record, offset_of!(RwlAwdlSend, subtype))?;
            let [when] = at(record, offset_of!(RwlAwdlSend, when))?;
            let window = word(record, offset_of!(RwlAwdlSend, window))?;
            let offset = word(record, offset_of!(RwlAwdlSend, offset))?;
            Asked::Send {
                to: one(offset_of!(RwlAwdlSend, to))?,
                kind,
                when: match when {
                    RWL_AWDL_SEND_NOW => When::Now,
                    RWL_AWDL_SEND_WINDOW => When::Slot((window % SLOT_NUMBERS) as u16, offset),
                    RWL_AWDL_SEND_PEER => When::WithPeer,
                    _ => return None,
                },
                within: word(record, offset_of!(RwlAwdlSend, within))?,
                elements: elements(record, size_of::<RwlAwdlSend>(), RWL_AWDL_RECORDS_MAX)?,
            }
        }
        RWL_AWDL_REQUEST_SEQUENCE if record.len() >= size_of::<RwlAwdlSequence>() => {
            return Some(Request::Wish(std::array::from_fn(|window| {
                let of = |field| {
                    offset_of!(RwlAwdlSequence, windows)
                        + window * size_of::<RwlAwdlChannel>()
                        + field
                };
                let channel = at(record, of(offset_of!(RwlAwdlChannel, channel)));
                let band = at(record, of(offset_of!(RwlAwdlChannel, band)));
                match (channel, band) {
                    // Its numbers are used again in the 6 GHz band, where the link has none.
                    (Some([channel]), Some([RWL_BAND_2 | RWL_BAND_5])) => channel,
                    _ => 0,
                }
            })));
        }
        _ => return None,
    };
    Some(Request::Asked { id, asked })
}

/// An event being written: `size` bytes of zeros behind its header, filled by offset.
struct Record(Vec<u8>);

impl Record {
    fn new(kind: u32, id: u32, size: usize) -> Record {
        let mut record = Record(vec![0; size]);
        record.put(offset_of!(RwlHeader, kind), kind.to_le_bytes());
        record.put(offset_of!(RwlHeader, id), id.to_le_bytes());
        record
    }

    fn put<const N: usize>(&mut self, at: usize, bytes: [u8; N]) {
        self.0[at..at + N].copy_from_slice(&bytes);
    }

    /// A place on the air: `channel` at 20 MHz, or nowhere for 0.
    fn put_channel(&mut self, at: usize, channel: u8) {
        if channel != 0 {
            let band = if channel <= 14 {
                RWL_BAND_2
            } else {
                RWL_BAND_5
            };
            self.put(at + offset_of!(RwlAwdlChannel, channel), [channel]);
            self.put(at + offset_of!(RwlAwdlChannel, band), [band]);
            self.put(at + offset_of!(RwlAwdlChannel, width), 20_u16.to_le_bytes());
        }
    }

    /// The record, its length written.
    fn done(mut self) -> Vec<u8> {
        let length = self.0.len() as u32;
        self.put(offset_of!(RwlHeader, length), length.to_le_bytes());
        self.0
    }
}

/// AWDL is on, off, or can't be. The address is the guest's where it is on or off, and says that
/// it isn't why where it can't be.
pub(super) fn state(state: State, address: Address) -> Vec<u8> {
    let (state, address) = match state {
        State::On => (RWL_AWDL_ON, address),
        State::Off => (RWL_AWDL_OFF, address),
        State::Busy => (RWL_AWDL_BUSY, Address([0; 6])),
        State::Refused => (RWL_AWDL_REFUSED, Address([0; 6])),
    };
    let mut r = Record::new(RWL_AWDL_EVENT_STATE, 0, size_of::<RwlAwdlState>());
    r.put(offset_of!(RwlAwdlState, state), state.to_le_bytes());
    r.put(offset_of!(RwlAwdlState, address), address.0);
    r.done()
}

/// A frame that was heard, `body` from its category on.
pub(super) fn frame(heard: &Heard, body: &[u8]) -> Vec<u8> {
    let mut r = Record::new(RWL_AWDL_EVENT_FRAME, 0, size_of::<RwlAwdlFrame>());
    r.put(offset_of!(RwlAwdlFrame, time), heard.at.to_le_bytes());
    r.put_channel(offset_of!(RwlAwdlFrame, channel), heard.channel);
    let signal = i16::from(heard.signal.unwrap_or(0));
    r.put(offset_of!(RwlAwdlFrame, signal), signal.to_le_bytes());
    r.put(offset_of!(RwlAwdlFrame, from), heard.from.0);
    let bit = |is: bool, bit: u32| if is { bit } else { 0 };
    let flags = bit(heard.exact, RWL_AWDL_FRAME_EXACT) | bit(heard.again, RWL_AWDL_FRAME_RETRY);
    r.put(offset_of!(RwlAwdlFrame, flags), flags.to_le_bytes());
    r.0.extend(&body[..body.len().min(RWL_AWDL_BODY_MAX as usize)]);
    r.done()
}

/// The link's time.
pub(super) fn clock(time: &Time) -> Vec<u8> {
    let mut r = Record::new(RWL_AWDL_EVENT_CLOCK, 0, size_of::<RwlAwdlClock>());
    r.put(offset_of!(RwlAwdlClock, now), time.now.to_le_bytes());
    // The guest's clock has no time before it started: such a slot's next one is told.
    let (start, slot) = match u64::try_from(time.start) {
        Ok(start) => (start, time.slot),
        Err(_) => (
            SLOT.saturating_sub(time.start.unsigned_abs()),
            (time.slot + 1) % SLOT_NUMBERS as u16,
        ),
    };
    r.put(offset_of!(RwlAwdlClock, start), start.to_le_bytes());
    let window = u32::from(slot);
    r.put(offset_of!(RwlAwdlClock, window), window.to_le_bytes());
    r.put(offset_of!(RwlAwdlClock, master), time.master.0);
    for window in 0..RWL_AWDL_WINDOWS {
        if time.served.slots.has(window) {
            let place = offset_of!(RwlAwdlClock, windows) + window * size_of::<RwlAwdlChannel>();
            r.put_channel(place, time.served.channel);
        }
    }
    r.done()
}

/// What became of the frame the guest numbered `id`.
pub(super) fn sent(id: u32, outcome: Outcome) -> Vec<u8> {
    result(
        id,
        match outcome {
            Outcome::Heard => RWL_AWDL_SENT_OK,
            Outcome::Unheard => RWL_AWDL_SENT_UNHEARD,
            Outcome::Expired => RWL_AWDL_SENT_EXPIRED,
        },
    )
}

/// The request `id` can't be carried out.
pub(super) fn refused(id: u32) -> Vec<u8> {
    result(id, RWL_AWDL_SENT_REFUSED)
}

fn result(id: u32, result: u32) -> Vec<u8> {
    let mut r = Record::new(RWL_AWDL_EVENT_SENT, id, size_of::<RwlAwdlSent>());
    r.put(offset_of!(RwlAwdlSent, result), result.to_le_bytes());
    r.done()
}
