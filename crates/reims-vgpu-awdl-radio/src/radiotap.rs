//! The radiotap header, which the kernel puts before each frame of a listener, and takes before
//! each one sent through it (Documentation/networking/mac80211-injection.rst).

/// Where the first field starts: after the version, the length and one word of what is there.
const FIRST: usize = 8;
/// Each field's alignment and size, by its bit, up to the last whose place this reads. A field not
/// known ends the reading, as nothing after it can be placed.
const FIELDS: [(usize, usize); 18] = [
    (8, 8), // the radio's time
    (1, 1), // flags
    (1, 1), // rate
    (2, 4), // channel
    (2, 2),
    (1, 1), // signal in dBm
    (1, 1),
    (2, 2),
    (2, 2),
    (2, 2),
    (1, 1),
    (1, 1), // antenna
    (1, 1),
    (1, 1),
    (2, 2), // receive flags
    (2, 2), // transmit flags
    (1, 1),
    (1, 1), // retries
];
/// The bits of the fields that are read.
const TIME: usize = 0;
const FLAGS: usize = 1;
const RATE: usize = 2;
const SIGNAL: usize = 5;
const ANTENNA: usize = 11;
const SENT: usize = 15;
const RETRIES: usize = 17;
/// The word of what is there goes on in the next word.
const MORE: u32 = 1 << 31;
/// And there the fields' numbers start again.
const AGAIN: usize = 29;
/// Of the flags: the frame's check sequence is at its end, and it was wrong.
const CHECKED: u8 = 0x10;
const BAD: u8 = 0x40;
/// Of the transmit flags: no node acknowledged it.
const FAILED: u16 = 1;
/// The rate of a frame for a group, 6 Mbit/s in halves of one: any node of either band can hear it.
pub const GROUPS_RATE: u8 = 12;
/// The head of a frame for a group: that rate, no wish about how it is sent, and the first two
/// antennas, the second in a word of its own. With no antenna named a driver picks one and keeps
/// it, which on one card was one that no other heard: of 90 frames each, 0 were heard with none
/// named, 73 with both.
const GROUPS: [u8; 17] = {
    let [a, b, c, d] = (1_u32 << RATE | 1 << ANTENNA | 1 << SENT | 1 << AGAIN | MORE).to_le_bytes();
    let [e, f, g, h] = (1_u32 << ANTENNA).to_le_bytes();
    // The rate, the first antenna, the wishes and the second antenna.
    let [i, j, k, l, m] = [GROUPS_RATE, 0, 0, 0, 1];
    [0, 0, 17, 0, a, b, c, d, e, f, g, h, i, j, k, l, m]
};

/// A frame from the listener.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Got<'a> {
    /// The radio's own time as it heard it, in microseconds.
    pub time: Option<u64>,
    /// Its signal in dBm.
    pub signal: Option<i8>,
    /// Of a frame that was sent here: whether a node acknowledged it, or whether it went out where
    /// it was for a group.
    pub sent: Option<bool>,
    /// Of a frame at one of the older rates, that rate in halves of a Mbit/s.
    pub rate: Option<u8>,
    /// Of a frame that was sent here, how many more times it was.
    pub retries: Option<u8>,
    /// The frame, without its check sequence.
    pub frame: &'a [u8],
}

fn word(bytes: &[u8], at: usize) -> Option<u32> {
    bytes
        .get(at..)?
        .first_chunk()
        .copied()
        .map(u32::from_le_bytes)
}

/// Reads what the listener gave. None for one with a header that doesn't add up, or that came
/// broken.
pub fn read(bytes: &[u8]) -> Option<Got<'_>> {
    let len = usize::from(u16::from_le_bytes(*bytes.get(2..)?.first_chunk()?));
    let (header, frame) = bytes.split_at_checked(len)?;
    let there = word(header, 4)?;
    let mut at = FIRST;
    let mut last = there;
    while last & MORE != 0 {
        last = word(header, at)?;
        at = at.checked_add(4)?;
    }
    let mut fields: [Option<&[u8]>; FIELDS.len()] = [None; FIELDS.len()];
    for (bit, ((align, size), field)) in FIELDS.iter().zip(&mut fields).enumerate() {
        if there >> bit & 1 == 0 {
            continue;
        }
        let from = at.checked_next_multiple_of(*align)?;
        at = from.checked_add(*size)?;
        *field = Some(header.get(from..at)?);
    }
    let first = |bit: usize| {
        fields
            .get(bit)
            .copied()
            .flatten()
            .and_then(|f| f.first().copied())
    };
    let flags = first(FLAGS).unwrap_or(0);
    if flags & BAD != 0 {
        return None;
    }
    let frame = if flags & CHECKED != 0 {
        frame.split_last_chunk::<4>()?.0
    } else {
        frame
    };
    let whole = |bit: usize| fields.get(bit).copied().flatten();
    Some(Got {
        time: (whole(TIME).and_then(<[u8]>::first_chunk).copied()).map(u64::from_le_bytes),
        signal: first(SIGNAL).map(u8::cast_signed),
        sent: (whole(SENT).and_then(<[u8]>::first_chunk).copied())
            .map(|flags| u16::from_le_bytes(flags) & FAILED == 0),
        rate: first(RATE),
        retries: first(RETRIES),
        frame,
    })
}

/// `frame` as the listener sends it: one for a group at a rate all can hear, and one for a node at
/// the rate the card finds for it.
pub fn write(frame: &[u8], group: bool) -> Vec<u8> {
    let mut b = Vec::with_capacity(frame.len().saturating_add(GROUPS.len()));
    if group {
        b.extend(GROUPS);
    } else {
        b.extend([0, 0, 10, 0]);
        b.extend((1_u32 << SENT).to_le_bytes());
        b.extend([0, 0]);
    }
    b.extend(frame);
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A header with `there` and the fields' bytes as they lie.
    fn header(there: &[u32], fields: &[u8]) -> Vec<u8> {
        let len = 4 + 4 * there.len() + fields.len();
        let mut b = vec![0, 0, len as u8, 0];
        for word in there {
            b.extend(word.to_le_bytes());
        }
        b.extend(fields);
        b
    }

    #[test]
    fn a_heard_frame_has_the_radio_s_time_and_signal() {
        // As mac80211 writes one: time, flags, rate, channel, signal, antenna, receive flags.
        let there = 1 | 1 << 1 | 1 << 2 | 1 << 3 | 1 << 5 | 1 << 11 | 1 << 14;
        let mut fields = 0x0102_0304_0506_0708_u64.to_le_bytes().to_vec();
        fields.extend([CHECKED, 12, 0x85, 0x09, 0xa0, 0, 0xc4, 0, 0, 0]);
        let mut b = header(&[there], &fields);
        b.extend([0xd0, 0, 1, 2, 9, 9, 9, 9]);
        let got = read(&b).unwrap();
        assert_eq!(got.time, Some(0x0102_0304_0506_0708));
        assert_eq!((got.signal, got.sent), (Some(-60), None));
        assert_eq!(got.frame, [0xd0, 0, 1, 2], "its check sequence is cut off");
        b[16] |= BAD;
        assert_eq!(read(&b), None);
    }

    #[test]
    fn more_words_come_before_the_first_field() {
        // One more word of antennas, so the time starts at the next multiple of eight.
        let mut fields = vec![0; 4];
        fields.extend(77_u64.to_le_bytes());
        let mut b = header(&[1 | MORE, 1 << 5], &fields);
        b.extend([8, 0]);
        let got = read(&b).unwrap();
        assert_eq!((got.time, got.frame), (Some(77), &[8, 0][..]));
    }

    #[test]
    fn a_sent_frame_has_its_outcome() {
        for (flags, heard) in [(0, true), (FAILED as u8, false), (2, true)] {
            let b = header(&[1 << 2 | 1 << 15 | 1 << 17], &[24, 0, flags, 0, 3]);
            let got = read(&b).unwrap();
            assert_eq!(got.sent, Some(heard));
            assert_eq!((got.rate, got.retries), (Some(24), Some(3)));
        }
    }

    #[test]
    fn a_header_cut_short_is_nothing() {
        let mut fields = 5_u64.to_le_bytes().to_vec();
        fields.extend([0, 12, 0x85, 0x09, 0xa0, 0, 0xc4]);
        let whole = header(&[0b10_1111], &fields);
        for len in 0..whole.len() {
            assert_eq!(read(&whole[..len]), None);
            // Its own length says less than its fields need.
            let mut less = whole.clone();
            less[2] = len as u8;
            assert_eq!(read(&less), None);
        }
        assert!(read(&whole).unwrap().frame.is_empty());
    }

    #[test]
    fn what_is_written_reads_back() {
        for group in [true, false] {
            let b = write(&[1, 2, 3], group);
            let got = read(&b).unwrap();
            assert_eq!((got.sent, got.frame), (Some(true), &[1, 2, 3][..]));
            assert_eq!(got.rate, group.then_some(GROUPS_RATE));
        }
        // The very head that was measured on a card.
        let measured = 0x0000_1100_0488_00a0_0008_0000_0c00_0000_u128;
        assert_eq!(GROUPS[..16], measured.to_be_bytes());
        assert_eq!(GROUPS[16], 1);
    }
}
