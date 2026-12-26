//! The radiotap header, which the kernel puts before each frame of a listener, and takes before
//! each one sent through it (Documentation/networking/mac80211-injection.rst).

/// Where the first field starts: after the version, the length and one word of what is there.
const FIRST: usize = 8;
/// Each field's alignment and size, by its bit, up to the last whose place this reads. A field not
/// known ends the reading, as nothing after it can be placed.
const FIELDS: [(usize, usize); 22] = [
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
    (4, 8),
    (1, 3),  // 802.11n's rate
    (4, 8),  // which aggregate it came in
    (2, 12), // 802.11ac's rate
];
/// The bits of the fields that are read.
const TIME: usize = 0;
const FLAGS: usize = 1;
const RATE: usize = 2;
const SIGNAL: usize = 5;
const ANTENNA: usize = 11;
const SENT: usize = 15;
const RETRIES: usize = 17;
const HT: usize = 19;
const VHT: usize = 21;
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
/// The rate to name for it in the 5 GHz band, 24 Mbit/s, so that Intel's cards send 6. The kernel
/// gives the driver a named rate as its place in the band's list, which starts with 6 there. Intel's
/// drivers look that place up in their list of all rates, where the four that only the 2.4 GHz band
/// has come first (`iwl_mvm_get_inject_tx_rate` and `iwl_mld_get_inject_tx_rate`, read in Linux 6.6
/// to 7.3): 6 Mbit/s becomes 1, which the 5 GHz band doesn't have, and 24 becomes 6. Of 264 frames
/// for all from an Intel card on channel 44 another card heard none with 6 named and each with 24,
/// at 6 (measured). A driver that looks it up right sends 24, which every card of the band takes.
const NAMED_ON_5_GHZ: u8 = 48;
/// A frequency between the 2.4 GHz band's channels and the 5 GHz band's, in MHz.
const BETWEEN: u32 = 3000;
/// How a frame came, or was sent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum How {
    /// At one of the older rates, in halves of a Mbit/s.
    Older(u8),
    /// By 802.11n, with its MCS, which has the number of streams in it.
    Ht(u8),
    /// By 802.11ac, with its MCS and how many streams.
    Vht(u8, u8),
}

impl std::fmt::Display for How {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            How::Older(halves) => write!(f, "older rate {}", halves / 2),
            How::Ht(mcs) => write!(f, "802.11n MCS {mcs}"),
            How::Vht(mcs, streams) => write!(f, "802.11ac MCS {mcs} x{streams}"),
        }
    }
}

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
    /// How it came or was sent, where the header says.
    pub how: Option<How>,
    /// How wide its channel was, in MHz, where that is no older rate.
    pub wide: Option<u32>,
    /// How fast that is, in kbit/s.
    pub speed: Option<u32>,
    /// Of a frame that was sent here, how many more times it was.
    pub retries: Option<u8>,
    /// The frame, without its check sequence.
    pub frame: &'a [u8],
}

/// How many bits a carrier has in a symbol by each MCS, in sixths of one, from 0 on (IEEE 802.11,
/// 19.5 and 21.5).
const SIXTHS: [u32; 10] = [3, 6, 9, 12, 18, 24, 27, 30, 36, 40];
/// How many carriers of a channel have data, by its width of 20 MHz times 1, 2, 4 and 8.
const CARRIERS: [u32; 4] = [52, 108, 234, 468];

/// How fast one is, in kbit/s, by its MCS, how many streams, how wide its channel is as a place in
/// [`CARRIERS`], and whether the pause between its symbols is the `short` one.
fn speed(mcs: u8, streams: u8, wide: usize, short: bool) -> Option<u32> {
    let sixths = SIXTHS.get(usize::from(mcs))?;
    let streams = Some(u32::from(streams)).filter(|n| (1..=8).contains(n))?;
    let bits = CARRIERS.get(wide)?.checked_mul(*sixths)?;
    // A symbol is 4 us long, and nine tenths of that with the short pause.
    let kbits = bits.checked_mul(streams)?.checked_mul(250)? / 6;
    Some(if short {
        kbits.checked_mul(10)? / 9
    } else {
        kbits
    })
}

/// How wide the channel of one by 802.11n was, as a place in [`CARRIERS`], by the three bytes of its field.
/// One that doesn't say it is taken for 20 MHz, as the link is.
fn width_of_ht(field: &[u8]) -> usize {
    let is = matches!(*field, [known, flags, _] if known & 1 != 0 && flags & 3 == 1);
    is.into()
}

/// And of one by 802.11ac by its twelve. Others are a part of a wider channel, and 20 MHz of it.
fn width_of_vht(field: &[u8]) -> usize {
    match *field {
        [known, _, _, width, ..] if known & 0x40 != 0 => match width {
            1 | 5 | 6 | 14..=17 => 1,
            4 | 12 | 13 => 2,
            11 => 3,
            _ => 0,
        },
        _ => 0,
    }
}

/// The speed of one by 802.11n. One that doesn't say how long its pause is is taken for one with the long.
fn speed_of_ht(field: &[u8]) -> Option<u32> {
    let [known, flags, mcs] = *field else {
        return None;
    };
    let short = known & 4 != 0 && flags & 4 != 0;
    // Those from 32 on are odd ones, which no card uses by itself.
    let mcs = Some(mcs).filter(|mcs| *mcs < 32)?;
    speed(
        mcs % 8,
        (mcs / 8).saturating_add(1),
        width_of_ht(field),
        short,
    )
}

/// And of 802.11ac by its twelve, by the first of the four it may be for.
fn speed_of_vht(field: &[u8]) -> Option<u32> {
    let [known, _, flags, _, user, ..] = *field else {
        return None;
    };
    let short = known & 4 != 0 && flags & 4 != 0;
    speed(user >> 4, user & 15, width_of_vht(field), short)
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
    // The first byte of each says what of the rest is known, and the second of 802.11n's is flags.
    let how = match (whole(HT), whole(VHT), first(RATE)) {
        (Some([known, _, mcs]), ..) if known & 2 != 0 => Some(How::Ht(*mcs)),
        (_, Some([_, _, _, _, user, ..]), _) => Some(How::Vht(user >> 4, user & 15)),
        (.., Some(rate)) => Some(How::Older(rate)),
        _ => None,
    };
    Some(Got {
        time: (whole(TIME).and_then(<[u8]>::first_chunk).copied()).map(u64::from_le_bytes),
        signal: first(SIGNAL).map(u8::cast_signed),
        sent: (whole(SENT).and_then(<[u8]>::first_chunk).copied())
            .map(|flags| u16::from_le_bytes(flags) & FAILED == 0),
        rate: first(RATE),
        how,
        wide: match how {
            Some(How::Ht(_)) => whole(HT).map(width_of_ht),
            Some(How::Vht(..)) => whole(VHT).map(width_of_vht),
            Some(How::Older(_)) | None => None,
        }
        .map(|place| 20 << place),
        speed: match how {
            Some(How::Older(halves)) => Some(u32::from(halves).saturating_mul(500)),
            Some(How::Ht(_)) => whole(HT).and_then(speed_of_ht),
            Some(How::Vht(..)) => whole(VHT).and_then(speed_of_vht),
            None => None,
        },
        retries: first(RETRIES),
        frame,
    })
}

/// `frame` as the listener sends it to one node: at the rate the card finds for it.
pub fn for_one(frame: &[u8]) -> Vec<u8> {
    let mut b = vec![0, 0, 10, 0];
    b.extend((1_u32 << SENT).to_le_bytes());
    b.extend([0, 0]);
    b.extend(frame);
    b
}

/// `frame` as the listener sends it to a group: at a rate all can hear, and by the first two of the
/// card's `antennas`, a bit each. With none named a driver picks one and keeps it, which on one card
/// was one that no other heard: of 90 frames each, 0 were heard with none named, 73 with both. One
/// that the card doesn't have is never named, as a driver may pass it on as it is. The channel is
/// at `mhz`.
pub fn for_all(frame: &[u8], antennas: u32, mhz: u32) -> Vec<u8> {
    let rate = if mhz > BETWEEN {
        NAMED_ON_5_GHZ
    } else {
        GROUPS_RATE
    };
    let has = |antenna: u8| (antennas >> antenna & 1 != 0).then_some(antenna);
    let (first, second) = match (has(0), has(1)) {
        (None, second) => (second, None),
        both => both,
    };
    let mut there = 1_u32 << RATE | 1 << SENT;
    if first.is_some() {
        there |= 1 << ANTENNA;
    }
    if second.is_some() {
        there |= 1 << AGAIN | MORE;
    }
    let mut b = vec![0, 0, if second.is_some() { 17 } else { 12 }, 0];
    b.extend(there.to_le_bytes());
    if second.is_some() {
        b.extend((1_u32 << ANTENNA).to_le_bytes());
    }
    // The rate, the antenna, no wish about how it is sent, and the other antenna.
    b.extend([rate, first.unwrap_or(0), 0, 0]);
    b.extend(second);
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
    fn a_frame_says_how_it_came() {
        // The receive flags, and 802.11n's three bytes behind them.
        let mut b = header(&[1 << 14 | 1 << 19], &[0, 0, 7, 0, 15]);
        b.extend([8, 0]);
        let got = read(&b).unwrap();
        assert_eq!((got.how, got.frame), (Some(How::Ht(15)), &[8, 0][..]));
        assert_eq!(got.wide, Some(20));
        // An aggregate's eight bytes from the next multiple of four, and 802.11ac's twelve.
        let fields = [&[0; 8][..], &[0x44, 0, 4, 4, 0x92, 0, 0, 0, 0, 0, 0, 0]].concat();
        let mut b = header(&[1 << 20 | 1 << 21], &fields);
        b.extend([8, 0]);
        let got = read(&b).unwrap();
        assert_eq!((got.how, got.frame), (Some(How::Vht(9, 2)), &[8, 0][..]));
        assert_eq!(got.wide, Some(80));
        let b = header(&[1 << 2], &[108]);
        let got = read(&b).unwrap();
        assert_eq!((got.how, got.rate), (Some(How::Older(108)), Some(108)));
        assert_eq!(got.wide, None);
        assert_eq!(How::Older(108).to_string(), "older rate 54");
    }

    #[test]
    fn a_frame_says_how_fast_it_was() {
        let ht = |field: [u8; 3]| read(&header(&[1 << 19], &field)).unwrap().speed;
        // Which of the width, the MCS and the pause are known, 40 MHz and the short pause, and the MCS.
        for (field, kbits) in [
            ([7, 0, 0], Some(6_500)),
            ([7, 0, 7], Some(65_000)),
            ([7, 4, 7], Some(72_222)),
            ([7, 1, 15], Some(270_000)),
            ([7, 5, 15], Some(300_000)),
            ([7, 2, 7], Some(65_000)), // the lower half of 40 MHz
            ([2, 5, 7], Some(65_000)), // nothing known but the MCS
            ([7, 0, 32], None),
            ([5, 0, 7], None),
        ] {
            assert_eq!(ht(field), kbits, "{field:?}");
        }
        let vht = |known: u8, flags: u8, width: u8, user: u8| {
            let field = [known, 0, flags, width, user, 0, 0, 0, 0, 0, 0, 0];
            read(&header(&[1 << 21], &field)).unwrap().speed
        };
        for (known, flags, width, user, kbits) in [
            (0x44, 0, 0, 0x81, Some(78_000)),
            (0x44, 0, 1, 0x91, Some(180_000)),
            (0x44, 0, 4, 0x92, Some(780_000)),
            (0x44, 4, 4, 0x92, Some(866_666)),
            (0x44, 4, 11, 0x92, Some(1_733_333)),
            (0x44, 0, 7, 0x71, Some(65_000)), // a quarter of 80 MHz
            (0, 4, 4, 0x71, Some(65_000)),    // neither the width nor the pause known
            (0x44, 0, 4, 0xa1, None),
            (0x44, 0, 4, 0x70, None),
        ] {
            let got = vht(known, flags, width, user);
            assert_eq!(got, kbits, "{known:x} {flags} {width} {user:x}");
        }
        let older = |halves| read(&header(&[1 << 2], &[halves])).unwrap().speed;
        assert_eq!((older(108), older(12)), (Some(54_000), Some(6_000)));
        assert_eq!(read(&header(&[0], &[])).unwrap().speed, None);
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
        let one = for_one(&[1, 2, 3]);
        let got = read(&one).unwrap();
        assert_eq!((got.sent, got.rate), (Some(true), None));
        assert_eq!(got.frame, [1, 2, 3]);
        for antennas in 0..16 {
            let all = for_all(&[1, 2, 3], antennas, 2437);
            let got = read(&all).unwrap();
            assert_eq!((got.sent, got.rate), (Some(true), Some(GROUPS_RATE)));
            assert_eq!(got.frame, [1, 2, 3]);
        }
    }

    #[test]
    fn a_frame_for_a_group_names_the_antennas_the_card_has_and_no_other() {
        let head = |antennas: u32| for_all(&[], antennas, 2437);
        // The very head that was measured on a card with two.
        let both = [
            0,
            0,
            17,
            0,
            4,
            0x88,
            0,
            0xa0,
            0,
            8,
            0,
            0,
            GROUPS_RATE,
            0,
            0,
            0,
            1,
        ];
        assert_eq!(head(0b11), both);
        assert_eq!(head(0b1111), both, "more than a frame can name");
        assert_eq!(
            head(0b01),
            [0, 0, 12, 0, 4, 0x88, 0, 0, GROUPS_RATE, 0, 0, 0]
        );
        assert_eq!(
            head(0b10),
            [0, 0, 12, 0, 4, 0x88, 0, 0, GROUPS_RATE, 1, 0, 0]
        );
        for none in [0, 0b100] {
            assert_eq!(
                head(none),
                [0, 0, 12, 0, 4, 0x80, 0, 0, GROUPS_RATE, 0, 0, 0]
            );
        }
    }

    #[test]
    fn on_5_ghz_a_frame_for_a_group_names_the_rate_that_intel_s_driver_sends_as_6() {
        // The band's rates in Mbit/s, as every card has them, and those of Intel's driver's table.
        let band = [6, 9, 12, 18, 24, 36, 48, 54];
        let table = [1, 2, 5, 11, 6, 9, 12, 18, 24, 36, 48, 54];
        for mhz in [5180, 5220, 5745, 5805] {
            let rate = read(&for_all(&[], 0b11, mhz)).unwrap().rate.unwrap();
            let place = band.iter().position(|r| r * 2 == rate).unwrap();
            assert_eq!(table[place] * 2, GROUPS_RATE, "{mhz}");
        }
        // On 2.4 GHz a rate has one place in both.
        for mhz in [2412, 2437, 2472] {
            assert_eq!(
                read(&for_all(&[], 0b11, mhz)).unwrap().rate,
                Some(GROUPS_RATE)
            );
        }
    }
}
