//! The channel sequence: the channel a node is on in each of a round's sixteen slots, or none.
//!
//! Every sequence Apple's devices send has sixteen entries of one slot each, and none that
//! repeats or fills (the paper, section 6.3), so any other form is refused.

use crate::bytes::Reader;

/// A round's slots.
pub const SLOTS: usize = 16;

/// How long the entries are, and which byte of one is the channel's number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Form {
    /// The number alone.
    Plain,
    /// Flags, then the number.
    Flagged,
    /// The number, then its operating class.
    Classed,
}

/// One slot's entry, as it is sent: a channel, or no channel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Entry {
    channel: u8,
    /// The other byte of its form: flags, or an operating class.
    other: u8,
}

/// A channel sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sequence {
    form: Form,
    entries: [Entry; SLOTS],
}

/// Some of a round's slots, a bit each, the lowest the first slot's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Slots(pub u16);

impl Slots {
    /// All of them.
    pub const ALL: Slots = Slots(u16::MAX);

    /// Whether `slot` is one of them.
    pub fn has(self, slot: usize) -> bool {
        u32::try_from(slot).is_ok_and(|s| self.0.checked_shr(s).is_some_and(|b| b & 1 != 0))
    }

    /// Those in both.
    pub fn and(self, other: Slots) -> Slots {
        Slots(self.0 & other.0)
    }

    /// How many there are.
    pub fn count(self) -> u32 {
        self.0.count_ones()
    }

    /// Whether there are none.
    pub fn none(self) -> bool {
        self.0 == 0
    }
}

/// The bytes before the entries: how many there are less one, their form, how often each repeats,
/// how many windows each is on for less one, and the channel to fill up with (none).
const HEAD: usize = 6;

impl Sequence {
    /// `channel` in every slot of `slots`, and no channel in the others.
    pub fn one(channel: u8, slots: Slots) -> Sequence {
        let mut channels = [0; SLOTS];
        for (slot, c) in channels.iter_mut().enumerate() {
            if slots.has(slot) {
                *c = channel;
            }
        }
        Sequence::over(channels)
    }

    /// The channel of each slot in turn, 0 for none.
    pub fn over(channels: [u8; SLOTS]) -> Sequence {
        Sequence {
            form: Form::Classed,
            entries: channels.map(|channel| Entry {
                channel,
                other: class(channel),
            }),
        }
    }

    /// The sequence at the front of `value`, an element's value, which may go on after it.
    pub fn read(value: &[u8]) -> Option<Sequence> {
        let mut r = Reader::new(value);
        let (count, form, repeats, windows, fill) = (r.u8()?, r.u8()?, r.u8()?, r.u8()?, r.le16()?);
        if (count, repeats, windows, fill) != (15, 0, 3, 0xffff) {
            return None;
        }
        let form = match form {
            0 => Form::Plain,
            1 => Form::Flagged,
            3 => Form::Classed,
            _ => return None,
        };
        let mut entries = [Entry::default(); SLOTS];
        for entry in &mut entries {
            let first = r.u8()?;
            *entry = match form {
                Form::Plain => Entry {
                    channel: first,
                    other: 0,
                },
                Form::Flagged => Entry {
                    channel: r.u8()?,
                    other: first,
                },
                Form::Classed => Entry {
                    channel: first,
                    other: r.u8()?,
                },
            };
        }
        Some(Sequence { form, entries })
    }

    /// Its bytes, as [`Sequence::read`] takes them.
    pub fn bytes(&self) -> Vec<u8> {
        let form = match self.form {
            Form::Plain => 0,
            Form::Flagged => 1,
            Form::Classed => 3,
        };
        let mut b = Vec::with_capacity(HEAD.saturating_add(SLOTS.saturating_mul(2)));
        b.extend([15, form, 0, 3, 0xff, 0xff]);
        for e in &self.entries {
            match self.form {
                Form::Plain => b.push(e.channel),
                Form::Flagged => b.extend([e.other, e.channel]),
                Form::Classed => b.extend([e.channel, e.other]),
            }
        }
        b
    }

    /// The slots it is on `channel` in.
    pub fn on(&self, channel: u8) -> Slots {
        let mut bits = 0;
        for e in self.entries.iter().rev() {
            bits = bits << 1 | u16::from(channel != 0 && e.channel == channel);
        }
        Slots(bits)
    }

    /// The channel of each slot in turn, 0 for none.
    pub fn channels(&self) -> [u8; SLOTS] {
        self.entries.map(|e| e.channel)
    }

    /// Whether it is on no channel at all.
    pub fn empty(&self) -> bool {
        self.entries.iter().all(|e| e.channel == 0)
    }

    /// Whether it is on one channel in every slot.
    pub fn whole(&self) -> bool {
        let first = self.entries.first().map_or(0, |e| e.channel);
        first != 0 && self.on(first) == Slots::ALL
    }

    /// Use global operating class 128 for an 80 MHz channel with primary
    /// 149. Only convert a 20 MHz sequence confined to that primary.
    pub(crate) fn eighty(mut self) -> Option<Sequence> {
        if self.form != Form::Classed || self.empty() {
            return None;
        }
        for slot in &mut self.entries {
            match (slot.channel, slot.other) {
                (0, 0) => {}
                (149, 124) => slot.other = 128,
                _ => return None,
            }
        }
        Some(self)
    }

    /// The same sequence as a radio serves it that stays on `channel` and is there in `slots`: that
    /// channel in those slots, as this sequence writes it where it does, and none in the others. A
    /// peer sends into every slot it believes both are on, so a slot named and not served loses
    /// its frames.
    pub fn served(&self, channel: u8, slots: Slots) -> Sequence {
        let entry = self
            .entries
            .iter()
            .copied()
            .find(|e| e.channel == channel)
            .unwrap_or(Entry {
                channel,
                other: match self.form {
                    Form::Classed => class(channel),
                    Form::Plain | Form::Flagged => 0,
                },
            });
        let mut entries = [Entry::default(); SLOTS];
        for (slot, e) in entries.iter_mut().enumerate() {
            if slots.has(slot) {
                *e = entry;
            }
        }
        Sequence {
            form: self.form,
            entries,
        }
    }
}

/// The operating class of `channel` at 20 MHz (IEEE 802.11, annex E, the global classes).
fn class(channel: u8) -> u8 {
    match channel {
        1..=13 => 81,
        36..=48 => 115,
        149..=161 => 124,
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sequence of the form recent Apple devices send: 44 in slots 0, 1, 2, 9 and 10, 6 in 8.
    const PHONE: [u8; 38] = [
        15, 3, 0, 3, 0xff, 0xff, 44, 0x80, 44, 0x80, 44, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 6,
        0x51, 44, 0x80, 44, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ];

    /// macOS drops a node whose sequence names a channel with operating class 0.
    #[test]
    fn a_sequence_of_several_channels_has_the_class_of_each() {
        let mut channels = [0; SLOTS];
        channels[..5].copy_from_slice(&[6, 44, 149, 157, 0]);
        let s = Sequence::over(channels);
        let bytes = [6, 81, 44, 115, 149, 124, 157, 124, 0, 0];
        assert_eq!(s.bytes()[HEAD..HEAD + 10], bytes);
        assert_eq!(Sequence::read(&s.bytes()), Some(s));
        assert_eq!(s.on(149), Slots(0b100));
        assert_eq!(Sequence::one(6, Slots::ALL), Sequence::over([6; SLOTS]));
    }

    #[test]
    fn a_sequence_reads_and_writes_the_same_bytes() {
        let s = Sequence::read(&PHONE).unwrap();
        assert_eq!(s.bytes(), PHONE);
        assert_eq!(s.on(44), Slots(0b0000_0110_0000_0111));
        assert_eq!(s.on(6), Slots(1 << 8));
        assert!(s.on(149).none());
        assert!(s.on(0).none(), "no channel is not a channel");
    }

    #[test]
    fn each_form_names_the_same_slots() {
        let plain = [&[15, 0, 0, 3, 0xff, 0xff][..], &[6; 16]].concat();
        let flagged = [&[15, 1, 0, 3, 0xff, 0xff][..], &[0x2b, 6].repeat(16)].concat();
        for b in [plain, flagged] {
            let s = Sequence::read(&b).unwrap();
            assert_eq!(s.on(6), Slots::ALL);
            assert_eq!(s.bytes(), b);
        }
    }

    #[test]
    fn a_sequence_of_another_shape_is_refused() {
        for (at, value) in [(0, 14), (1, 2), (2, 1), (3, 0), (4, 0)] {
            let mut b = PHONE;
            b[at] = value;
            assert_eq!(Sequence::read(&b), None, "byte {at}");
        }
        assert_eq!(Sequence::read(&PHONE[..37]), None);
    }

    #[test]
    fn a_served_sequence_names_the_radio_s_channel_and_no_other() {
        let s = Sequence::read(&PHONE).unwrap();
        let served = s.served(44, Slots(0b11));
        assert_eq!(served.on(44), Slots(0b11));
        assert!(served.on(6).none());
        // As the guest writes that channel, its class included.
        assert_eq!(&served.bytes()[6..10], [44, 0x80, 44, 0x80]);
        // A channel the guest never names is written with its own class.
        assert_eq!(&s.served(149, Slots(1)).bytes()[6..10], [149, 124, 0, 0]);
        assert_eq!(served.bytes().len(), PHONE.len());
    }
}
