//! What the owner of an end and the service that has the radio say to each other, over a stream:
//! each message its length (4 bytes, little-endian), its kind (1 byte) and what it carries.
//!
//! The end stays with its guest's own process. The service alone may touch the radio, so it does
//! as little as it can: it puts an interface at the guest's address on the air, sends the frames
//! it is given, says what became of each, and hands up every frame of the link it hears.
//!
//! Either side is untrusted input to the other: a message longer than any, or one that can't be
//! read, ends the stream.

use crate::bytes::{Address, Reader};
use crate::sequence::{SLOTS, Slots};
use crate::template::Served;

/// The longest message after its length: the longest frame of the link, an action frame's head and
/// body, with this message's own fields before it.
pub const LONGEST: usize = crate::frame::LONGEST_BODY + 24 + 16;

/// The channels beside 6 on which the link's nodes meet, those in the 5 GHz band, that a guest
/// plans for: a bit each, as the device's wire has them. A guest's macOS that was told of one is in
/// that band for half of its windows by its own plan, whatever the radio serves.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Channels(pub u8);

impl Channels {
    /// Channel 44.
    pub const C44: Channels = Channels(1);
    /// Channel 149.
    pub const C149: Channels = Channels(2);
    /// Both.
    pub const ALL: Channels = Channels(3);
    /// No channel, but the word in [`Order::Join`] that the end takes [`Report::Moved`]. An end of
    /// before that word was there says nothing of it, and its radio stays on one channel.
    pub const MOVES: Channels = Channels(0x80);
    /// No channel, but the word in [`Report::May`] that the radio can stay on channel 149 for a whole
    /// session, which macOS wants for AirPlay: nothing else of the host's takes the card's time. It
    /// holds for when it is said: a host that joins a network on another channel later divides the
    /// card's time.
    pub const SOLO: Channels = Channels(0x40);

    /// The one for a radio on `channel`: none for channel 6, which every guest plans for.
    #[must_use]
    pub fn of(channel: u8) -> Channels {
        match channel {
            44 => Channels::C44,
            149 => Channels::C149,
            _ => Channels::default(),
        }
    }

    /// These, and the word that the end takes a move.
    #[must_use]
    pub fn and_moves(self) -> Channels {
        Channels(self.0 | Channels::MOVES.0)
    }

    /// Whether that word is there.
    pub fn moves(self) -> bool {
        self.0 & Channels::MOVES.0 != 0
    }

    /// Whether the radio can stay on one channel for a session ([`Channels::SOLO`]).
    pub fn solo(self) -> bool {
        self.0 & Channels::SOLO.0 != 0
    }

    /// Whether a guest that was told these plans for `channel` too. Every one does for channel 6.
    pub fn has(self, channel: u8) -> bool {
        channel == 6 || self.0 & Channels::of(channel).0 != 0
    }
}

/// What a guest that starts now is to plan for, which holds for as long as its device is there.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    /// The channels beside 6.
    pub channels: Channels,
    /// What the radio hears of 802.11n on its channel: the body of the HT Capabilities element,
    /// which the guest's macOS puts into its frames for the other nodes. Zeros are none.
    pub ht: [u8; 26],
    /// And of 802.11ac: that of VHT Capabilities.
    pub vht: [u8; 12],
}

/// A message to the service.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Order {
    /// Say which channels a guest that starts now is to plan for. The radio is put on none for it.
    Which,
    /// Say whether the host's card can carry the link. One that was never tried is tried for it,
    /// which takes some seconds.
    Can,
    /// Put a radio on the air for a node at this address, whose guest was told these channels: it
    /// is on one of them, or on channel 6, for as long as this stream has it, and on another of
    /// these later only where they say so ([`Channels::MOVES`]).
    Join(Address, Channels),
    /// Send this frame.
    Send {
        /// What its outcome is named by.
        number: u64,
        /// Whether it is for one node, whose acknowledgement counts.
        one: bool,
        /// The frame, from its frame control field on.
        bytes: Vec<u8>,
    },
    /// The guest's macOS plans to be on these channels from now on, one a slot, 0 for none. Only a
    /// guest that was told of sessions on one channel ([`Channels::SOLO`]) has it said: for one the
    /// radio goes where the guest plans to be, and no longer waits for data there.
    Plans([u8; SLOTS]),
}

/// A message from the service.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Report {
    /// What a guest is to plan for.
    May(Plan),
    /// Whether the host's card can carry the link, and a sentence that says so to the host's user.
    Can(bool, String),
    /// The radio is on the air, and serves this.
    Joined(Served),
    /// The radio is on another channel from now on, and serves this.
    Moved(Served),
    /// It can't be now: the host's own connection needs the radio, or another guest has it.
    Busy,
    /// It can't be: the host has no radio for it, or none that can have the guest's address.
    Refused,
    /// A frame was heard.
    Heard {
        /// How long before this message, in microseconds.
        ago: u32,
        /// Whether the radio itself noted the time.
        exact: bool,
        /// Its signal in dBm, where the radio says.
        signal: Option<i8>,
        /// The frame.
        bytes: Vec<u8>,
    },
    /// What became of a frame.
    Sent {
        /// The number it was given with.
        number: u64,
        /// Whether the node it was for acknowledged it, or, for a group's, whether it went out.
        heard: bool,
    },
}

/// A message with its length before it.
fn message(kind: u8, parts: &[&[u8]]) -> Vec<u8> {
    let len = parts.iter().fold(1_usize, |n, p| n.saturating_add(p.len()));
    let mut b = Vec::with_capacity(len.saturating_add(4));
    b.extend(u32::try_from(len).unwrap_or(u32::MAX).to_le_bytes());
    b.push(kind);
    for part in parts {
        b.extend(*part);
    }
    b
}

fn flag(r: &mut Reader<'_>) -> Option<bool> {
    match r.u8()? {
        0 => Some(false),
        1 => Some(true),
        _ => None,
    }
}

impl Order {
    /// The message's bytes.
    pub fn bytes(&self) -> Vec<u8> {
        match self {
            Order::Which => message(3, &[]),
            Order::Can => message(4, &[]),
            Order::Join(address, channels) => message(1, &[&address.0, &[channels.0]]),
            Order::Send { number, one, bytes } => {
                message(2, &[&number.to_le_bytes(), &[u8::from(*one)], bytes])
            }
            Order::Plans(channels) => message(5, &[channels]),
        }
    }

    /// The message in `bytes`, which follow its length.
    pub fn read(bytes: &[u8]) -> Option<Order> {
        let mut r = Reader::new(bytes);
        let order = match r.u8()? {
            1 => Order::Join(r.address()?, Channels(r.u8()?)),
            3 => Order::Which,
            4 => Order::Can,
            5 => Order::Plans(r.array()?),
            2 => {
                return Some(Order::Send {
                    number: r.array().map(u64::from_le_bytes)?,
                    one: flag(&mut r)?,
                    bytes: r.rest().to_vec(),
                });
            }
            _ => return None,
        };
        r.is_empty().then_some(order)
    }
}

impl Report {
    /// The message's bytes.
    pub fn bytes(&self) -> Vec<u8> {
        match self {
            Report::May(plan) => message(6, &[&[plan.channels.0], &plan.ht, &plan.vht]),
            Report::Can(can, says) => message(7, &[&[u8::from(*can)], says.as_bytes()]),
            Report::Joined(s) => message(1, &[&[s.channel], &s.slots.0.to_le_bytes()]),
            Report::Moved(s) => message(8, &[&[s.channel], &s.slots.0.to_le_bytes()]),
            Report::Busy => message(2, &[]),
            Report::Refused => message(3, &[]),
            Report::Heard {
                ago,
                exact,
                signal,
                bytes,
            } => {
                // 0 dBm is no signal a radio hears.
                let signal = signal.unwrap_or(0).to_le_bytes();
                let exact = [u8::from(*exact)];
                message(4, &[&ago.to_le_bytes(), &exact, &signal, bytes])
            }
            Report::Sent { number, heard } => {
                message(5, &[&number.to_le_bytes(), &[u8::from(*heard)]])
            }
        }
    }

    /// The message in `bytes`, which follow its length.
    pub fn read(bytes: &[u8]) -> Option<Report> {
        let mut r = Reader::new(bytes);
        let report = match r.u8()? {
            kind @ (1 | 8) => {
                let served = Served {
                    channel: r.u8()?,
                    slots: Slots(r.le16()?),
                };
                if kind == 1 {
                    Report::Joined(served)
                } else {
                    Report::Moved(served)
                }
            }
            2 => Report::Busy,
            3 => Report::Refused,
            4 => {
                return Some(Report::Heard {
                    ago: r.le32()?,
                    exact: flag(&mut r)?,
                    signal: r
                        .array()
                        .map(i8::from_le_bytes)
                        .map(|s| (s != 0).then_some(s))?,
                    bytes: r.rest().to_vec(),
                });
            }
            5 => Report::Sent {
                number: r.array().map(u64::from_le_bytes)?,
                heard: flag(&mut r)?,
            },
            6 => Report::May(Plan {
                channels: Channels(r.u8()?),
                ht: r.array()?,
                vht: r.array()?,
            }),
            7 => {
                let can = flag(&mut r)?;
                return Some(Report::Can(can, String::from_utf8(r.rest().to_vec()).ok()?));
            }
            _ => return None,
        };
        r.is_empty().then_some(report)
    }
}

/// The bytes of a stream that came and are not yet read as messages.
#[derive(Clone, Debug, Default)]
pub struct Inbox(Vec<u8>);

/// The stream's other side sent what is no message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NoMessage;

impl Inbox {
    /// Takes bytes as they came. The caller reads no more of the stream than one buffer before it
    /// asks for the messages, which bounds what waits here.
    pub fn take(&mut self, bytes: &[u8]) {
        self.0.extend(bytes);
    }

    /// The next whole message's bytes, after its length.
    pub fn message(&mut self) -> Result<Option<Vec<u8>>, NoMessage> {
        let Some((len, rest)) = self.0.split_first_chunk() else {
            return Ok(None);
        };
        let len = usize::try_from(u32::from_le_bytes(*len)).map_err(|_| NoMessage)?;
        if len == 0 || len > LONGEST {
            return Err(NoMessage);
        }
        let Some(message) = rest.get(..len).map(<[u8]>::to_vec) else {
            return Ok(None);
        };
        self.0.drain(..len.saturating_add(4));
        Ok(Some(message))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn whole(bytes: &[u8]) -> Vec<u8> {
        let mut inbox = Inbox::default();
        inbox.take(bytes);
        inbox.message().unwrap().unwrap()
    }

    #[test]
    fn each_message_reads_back() {
        let bytes = vec![0xd0; 30];
        for order in [
            Order::Which,
            Order::Can,
            Order::Join(Address([2, 0, 0, 0, 0, 1]), Channels::C149),
            Order::Send {
                number: 1 << 40,
                one: true,
                bytes: bytes.clone(),
            },
            Order::Plans(std::array::from_fn(|slot| slot as u8)),
        ] {
            assert_eq!(Order::read(&whole(&order.bytes())), Some(order));
        }
        let served = Served {
            channel: 149,
            slots: Slots(0x8001),
        };
        for report in [
            Report::May(Plan {
                channels: Channels::ALL,
                ht: [1; 26],
                vht: [2; 12],
            }),
            Report::Can(true, "It can.".into()),
            Report::Joined(served),
            Report::Moved(served),
            Report::Busy,
            Report::Refused,
            Report::Heard {
                ago: 700,
                exact: true,
                signal: Some(-61),
                bytes: bytes.clone(),
            },
            Report::Heard {
                ago: 0,
                exact: false,
                signal: None,
                bytes,
            },
            Report::Sent {
                number: 7,
                heard: false,
            },
        ] {
            assert_eq!(Report::read(&whole(&report.bytes())), Some(report));
        }
    }

    #[test]
    fn every_guest_plans_for_channel_6_and_for_what_it_was_told() {
        let has = |c: Channels| [6, 44, 149, 36, 0].map(|channel| c.has(channel));
        assert_eq!(has(Channels::default()), [true, false, false, false, false]);
        assert_eq!([6, 44, 149].map(|c| Channels::of(c).0), [0, 1, 2]);
        assert_eq!(has(Channels::C44), [true, true, false, false, false]);
        assert_eq!(has(Channels(0xff)), [true, true, true, false, false]);
        for word in [Channels::MOVES, Channels::SOLO] {
            assert_eq!(has(word), has(Channels::default()));
        }
        assert!(Channels::SOLO.solo() && !Channels::ALL.and_moves().solo());
        assert!(!Channels::SOLO.moves());
        assert!(Channels::C44.and_moves().moves() && !Channels::ALL.moves());
    }

    #[test]
    fn messages_come_whole_however_the_stream_is_cut() {
        let (a, b) = (Report::Busy, Report::Refused);
        let stream = [a.bytes(), b.bytes()].concat();
        let mut inbox = Inbox::default();
        let mut got = Vec::new();
        for byte in stream {
            inbox.take(&[byte]);
            while let Some(m) = inbox.message().unwrap() {
                got.push(Report::read(&m).unwrap());
            }
        }
        assert_eq!(got, [a, b]);
    }

    #[test]
    fn what_is_no_message_is_refused() {
        for len in [0, LONGEST as u32 + 1, u32::MAX] {
            let mut inbox = Inbox::default();
            inbox.take(&len.to_le_bytes());
            assert_eq!(inbox.message(), Err(NoMessage));
        }
        for bytes in [
            &[][..],
            &[9],
            &[1, 2, 3],
            &[3, 0],
            &[5, 6, 6],
            &[6],
            &[7, 1, 0xff],
            &[2, 0],
            &[5, 0, 0, 0, 0, 0, 0, 0, 0, 2],
        ] {
            assert_eq!(Order::read(bytes), None);
            assert_eq!(Report::read(bytes), None);
        }
    }

    #[test]
    fn the_longest_frame_fits() {
        let send = Order::Send {
            number: 0,
            one: false,
            bytes: vec![0; crate::frame::LONGEST_BODY + 24],
        };
        assert_eq!(Order::read(&whole(&send.bytes())), Some(send));
    }
}
