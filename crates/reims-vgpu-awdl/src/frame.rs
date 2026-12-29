//! The link's frames on the air: 802.11 management action frames for its state, and 802.11 data
//! frames for what its nodes send each other. A frame here starts at its frame control field and
//! has no frame check sequence.

use crate::bytes::{Address, Reader};
use crate::element::{self, Broken, Element};

/// The network every frame of the link names (the paper, section 5.2).
pub const NETWORK: Address = Address([0x00, 0x25, 0x00, 0xff, 0x94, 0x73]);

/// The front of an action frame's body: a vendor's action (127), Apple's identifier, the link's
/// type (8) and the first version of its format (1.0).
const ACTION: [u8; 6] = [127, 0x00, 0x17, 0xf2, 8, 0x10];
/// Where the frame's kind is in its body.
const KIND_AT: usize = 6;
/// Where the time it was sent at is, after which the time it was written at follows.
pub(crate) const SENT_AT: usize = 8;
/// Where its elements start.
pub(crate) const ELEMENTS_AT: usize = 16;
/// The longest body taken, sent or heard: an 802.11 management frame's (IEEE 802.11, 9.2.4.7.1).
pub const LONGEST_BODY: usize = 2304;

/// The front of a data frame's body: SNAP with Apple's identifier and the link's protocol, then
/// the two bytes the link's own header starts with, as Apple's devices send them.
const DATA: [u8; 10] = [0xaa, 0xaa, 3, 0x00, 0x17, 0xf2, 8, 0, 3, 4];
/// The one protocol the link carries, IPv6 (the paper, section 5.2).
pub const IPV6: u16 = 0x86dd;
/// The most a data frame carries: an IPv6 packet of an Ethernet interface's size.
pub const LONGEST_PACKET: usize = 1500;
/// The most frames taken out of one aggregate. An 802.11n receiver takes aggregates of 7,935 bytes
/// at most, which hold no more of the smallest IPv6 packet's subframes.
pub(crate) const MOST_JOINED: usize = 128;

/// The kind of the periodic action frame, which carries the timers.
pub const PERIODIC: u8 = 0;
/// The kind of the longer action frame, which carries the node's name and services too.
pub const FULL: u8 = 3;

/// Why a frame was not taken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused {
    /// It isn't one of the link's, as most frames a radio hears.
    NotTheLinks,
    /// It is cut short.
    Short,
    /// Its elements don't add up.
    Elements,
    /// It is longer than any frame of its kind can be.
    Long,
    /// It carries a protocol other than IPv6, or the link's long header, which nothing here reads.
    Protocol,
}

impl From<Broken> for Refused {
    fn from(Broken: Broken) -> Refused {
        Refused::Elements
    }
}

/// An action frame of the link, as heard.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Action<'a> {
    /// Whom it is for.
    pub to: Address,
    /// Who sent it.
    pub from: Address,
    /// What kind it is: [`PERIODIC`], [`FULL`], or one not known here, which is the guest's to
    /// read.
    pub kind: u8,
    /// When it was sent, in its sender's own microseconds.
    pub sent: u32,
    /// When it was written, in its sender's own microseconds.
    pub written: u32,
    /// Its body, from its category on.
    pub body: &'a [u8],
    /// Its elements. Each one's place is counted from the first element's start.
    pub elements: Vec<Element<'a>>,
}

/// A data frame of the link, as heard: one Ethernet frame, or more where the sender put several
/// in one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Data {
    /// Who sent it.
    pub from: Address,
    /// Each frame's destination, and its IPv6 packet.
    pub packets: Vec<(Address, Vec<u8>)>,
}

/// A frame of the link, as heard.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame<'a> {
    /// Its number in its sender's order.
    pub number: u16,
    /// Whether its sender sent it before, having missed the acknowledgement. A radio may hand up
    /// both.
    pub again: bool,
    /// What it is.
    pub is: Is<'a>,
}

/// What a frame is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Is<'a> {
    /// An action frame.
    Action(Action<'a>),
    /// A data frame.
    Data(Data),
}

/// The front of an 802.11 frame with three addresses.
struct Head {
    control: [u8; 2],
    to: Address,
    from: Address,
    network: Address,
    number: u16,
}

fn head(r: &mut Reader<'_>) -> Option<Head> {
    let control = r.array()?;
    r.le16()?; // the time the sender keeps the air for
    Some(Head {
        control,
        to: r.address()?,
        from: r.address()?,
        network: r.address()?,
        number: r.le16()?,
    })
}

/// Reads one frame a radio heard.
pub fn read(bytes: &[u8]) -> Result<Frame<'_>, Refused> {
    let mut r = Reader::new(bytes);
    let h = head(&mut r).ok_or(Refused::NotTheLinks)?;
    let [type_byte, flags] = h.control;
    // Neither to nor from an access point, not a fragment, and not encrypted: the link has none.
    if h.network != NETWORK || !h.from.is_one_node() || flags & 0b0100_0111 != 0 {
        return Err(Refused::NotTheLinks);
    }
    let is = match type_byte {
        0xd0 => Is::Action(action(h.to, h.from, r.rest())?),
        0x08 => Is::Data(Data {
            from: h.from,
            packets: vec![(h.to, packet(r.rest())?)],
        }),
        0x88 => {
            // The priority (4 bits), and whether several frames are in this one (bit 7).
            let aggregate = r.le16().ok_or(Refused::Short)? & 0x80 != 0;
            let packets = if aggregate {
                aggregated(r)?
            } else {
                vec![(h.to, qos_packet(r.rest(), flags)?)]
            };
            Is::Data(Data {
                from: h.from,
                packets,
            })
        }
        _ => return Err(Refused::NotTheLinks),
    };
    Ok(Frame {
        number: h.number,
        again: flags & 0x08 != 0,
        is,
    })
}

/// The receive mask of two streams with HT MCS 0 through 15.
const TWO_STREAMS: [u8; 10] = [255, 255, 0, 0, 0, 0, 0, 0, 0, 0];

/// The one element of this kind, if there is exactly one.
fn only<'a>(elements: &[Element<'a>], kind: u8) -> Option<Element<'a>> {
    let mut found = elements.iter().filter(|e| e.kind == kind);
    let first = *found.next()?;
    found.next().is_none().then_some(first)
}

/// The two-stream 802.11n offer the radio can adapt to its channel.
/// Leave existing 802.11ac offers and other formats alone.
fn two_streams(bytes: &[u8]) -> Option<(Action<'_>, Element<'_>)> {
    if !bytes.starts_with(&[0xd0, 0]) {
        return None;
    }
    let Is::Action(action) = read(bytes).ok()?.is else {
        return None;
    };
    let ht = only(&action.elements, element::HT)?;
    if !matches!(action.kind, PERIODIC | FULL)
        || element::first(&action.elements, element::VHT).is_some()
        || ht.value.len() != 20
        || ht.value.get(5..15)? != TWO_STREAMS
    {
        return None;
    }
    Some((action, ht))
}

/// Advertise one receive stream in a discovery frame with a two-stream HT
/// element. Its ten receive mask bytes start at byte five of the value.
/// The first two cover MCS 0 through 7 and 8 through 15 respectively.
/// Leave other formats and frames with a separate 802.11ac offer alone.
pub fn offer_one_stream(bytes: &mut [u8]) {
    let Some((_, ht)) = two_streams(bytes) else {
        return;
    };
    // Element::at already points past the element's header.
    if let Some(mask) = bytes.get_mut(ht.at.saturating_add(24 + ELEMENTS_AT + 6)) {
        *mask = 0;
    }
}

/// Announce reception over 80 MHz on primary 149 in both channel
/// sequences. The radio supplies its 5 GHz capabilities at the time of
/// transmission. The guest keeps its original, portable template.
///
/// Only a two-stream HT announcement with two matching sequences can
/// change. Leave other formats, partial frames and existing VHT offers
/// alone. The result must still fit one action frame.
pub fn offer_eighty(bytes: &[u8], vht: [u8; 12]) -> Option<Vec<u8>> {
    use crate::bytes::put;
    use crate::clock::TIMERS_SEQUENCE;
    use crate::sequence::Sequence;

    const ELEMENTS: usize = 24 + ELEMENTS_AT;
    // One 802.11 VHT Capabilities element inside the link's element.
    const EXTRA: usize = element::HEAD + 2 + 12;
    if bytes.len() > 24 + LONGEST_BODY - EXTRA {
        return None;
    }
    let (action, offer) = two_streams(bytes)?;
    let timers = only(&action.elements, element::TIMERS)?;
    let slots = only(&action.elements, element::SEQUENCE)?;
    let named = Sequence::read(slots.value)?;
    if Sequence::read(timers.value.get(TIMERS_SEQUENCE..)?)? != named {
        return None;
    }
    let seq = named.eighty()?.bytes();

    let mut out = Vec::with_capacity(bytes.len().checked_add(EXTRA)?);
    out.extend_from_slice(bytes);
    let elements = out.get_mut(ELEMENTS..)?;
    let start = timers.at.checked_add(TIMERS_SEQUENCE)?;
    if !put(elements, start, &seq) || !put(elements, slots.at, &seq) {
        return None;
    }
    // HT supports a 40 MHz channel and the short guard interval there.
    *elements.get_mut(offer.at.checked_add(2)?)? |= 0x42;
    // Insert immediately after HT. Finish both writes at their original
    // offsets first, since either sequence may follow the offer.
    let end = ELEMENTS
        .checked_add(offer.at)?
        .checked_add(offer.value.len())?;
    let following = out.len().checked_sub(end)?;
    let mut value = [0; 14];
    let [id, len, fields @ ..] = &mut value;
    *id = 191;
    *len = 12;
    *fields = vht;
    element::add(&mut out, element::VHT, &value);
    out.get_mut(end..)?.rotate_left(following);
    Some(out)
}

/// Reads an action frame's body, from its category on.
pub fn action(to: Address, from: Address, body: &[u8]) -> Result<Action<'_>, Refused> {
    if !body.starts_with(&ACTION) {
        return Err(Refused::NotTheLinks);
    }
    if body.len() > LONGEST_BODY {
        return Err(Refused::Long);
    }
    let mut r = Reader::new(body);
    r.take(KIND_AT).ok_or(Refused::Short)?;
    let kind = r.u8().ok_or(Refused::Short)?;
    r.u8().ok_or(Refused::Short)?;
    Ok(Action {
        to,
        from,
        kind,
        sent: r.le32().ok_or(Refused::Short)?,
        written: r.le32().ok_or(Refused::Short)?,
        body,
        elements: element::walk(r.rest())?,
    })
}

/// A single QoS packet can have a second SNAP header outside the link's own.
/// Its last two bytes give the length of the entire inner body, including the
/// link's 16 bytes. Even a 1500-byte IPv6 packet can arrive this way.
fn qos_packet(body: &[u8], flags: u8) -> Result<Vec<u8>, Refused> {
    let Some(outer) = body.strip_prefix(&[0xaa, 0xaa, 3, 0, 0, 0]) else {
        return packet(body);
    };
    // With the Order bit set there can be HT Control after QoS Control.
    if flags & 0x80 != 0 {
        return Err(Refused::NotTheLinks);
    }
    let mut r = Reader::new(outer);
    let len = r.be16().ok_or(Refused::Short)?;
    if usize::from(len) != r.rest().len() {
        return Err(Refused::Protocol);
    }
    let bytes = packet(r.rest())?;
    let mut ip = Reader::new(&bytes);
    let [first, _, _, _, hi, lo, ..] = ip.array::<40>().ok_or(Refused::Short)?;
    if first >> 4 != 6 || usize::from(u16::from_be_bytes([hi, lo])) != ip.rest().len() {
        return Err(Refused::Protocol);
    }
    Ok(bytes)
}

/// The IPv6 packet in one data frame's body.
fn packet(body: &[u8]) -> Result<Vec<u8>, Refused> {
    let mut r = Reader::new(body);
    if r.array() != Some(DATA) {
        return Err(Refused::NotTheLinks);
    }
    r.le16().ok_or(Refused::Short)?; // the sender's count of its data frames
    // Zeros, or the start of a longer header, which only some of Apple's own services send.
    let long = r.le16().ok_or(Refused::Short)? != 0;
    if long || r.be16().ok_or(Refused::Short)? != IPV6 {
        return Err(Refused::Protocol);
    }
    if r.rest().len() > LONGEST_PACKET {
        return Err(Refused::Long);
    }
    Ok(r.rest().to_vec())
}

/// The packets in an aggregate, and whom each is for.
fn aggregated(r: Reader<'_>) -> Result<Vec<(Address, Vec<u8>)>, Refused> {
    let parts = parts(r)?.into_iter();
    parts.map(|(to, body)| Ok((to, packet(body)?))).collect()
}

/// The parts of an aggregate: each its two addresses, its length and its body, from a multiple of
/// four bytes on.
fn parts(mut r: Reader<'_>) -> Result<Vec<(Address, &[u8])>, Refused> {
    let mut parts = Vec::new();
    while !r.is_empty() {
        if parts.len() >= MOST_JOINED {
            return Err(Refused::Long);
        }
        let to = r.address().ok_or(Refused::Short)?;
        r.address().ok_or(Refused::Short)?;
        let len = usize::from(r.be16().ok_or(Refused::Short)?);
        parts.push((to, r.take(len).ok_or(Refused::Short)?));
        // 14 bytes of head and the body, filled up to a multiple of four; the last needs none.
        let fill = len.wrapping_add(14).wrapping_neg() & 3;
        if r.take(fill).is_none() {
            break;
        }
    }
    Ok(parts)
}

/// The frames that `bytes`, one that holds several packets, is taken apart into, each with the
/// whole one's number: what the cards that do that by themselves hand on. None where it is no such
/// frame, or doesn't add up.
pub fn apart(bytes: &[u8]) -> Option<Vec<Vec<u8>>> {
    read(bytes).ok()?;
    let (head, rest) = bytes.split_at_checked(24)?;
    let (&[first, second], body) = rest.split_first_chunk()?;
    if head.first() != Some(&0x88) || first & 0x80 == 0 {
        return None;
    }
    let parts = parts(Reader::new(body)).ok()?.into_iter();
    let one = |(to, body): (Address, &[u8])| {
        let mut frame = head.to_vec();
        frame.get_mut(4..10)?.copy_from_slice(&to.0);
        frame.extend([first & !0x80, second]);
        frame.extend(body);
        Some(frame)
    };
    parts.map(one).collect()
}

/// The front of an 802.11 frame of the link's. The card numbers the frames it sends.
fn begin(type_byte: u8, to: Address, from: Address, room: usize) -> Vec<u8> {
    let mut b = Vec::with_capacity(room.saturating_add(24));
    b.extend([type_byte, 0, 0, 0]);
    for address in [to, from, NETWORK] {
        b.extend(address.0);
    }
    b.extend([0, 0]);
    b
}

/// The action frame with this body, which starts at its category.
pub fn write_action(to: Address, from: Address, body: &[u8]) -> Vec<u8> {
    let mut b = begin(0xd0, to, from, body.len());
    b.extend(body);
    b
}

/// The front of an action frame's body, its two times still zero: the elements follow it.
pub fn begin_body(kind: u8) -> Vec<u8> {
    let mut b = ACTION.to_vec();
    b.extend([kind, 0]);
    b.resize(ELEMENTS_AT, 0);
    b
}

/// The data frame with this IPv6 packet, the sender's `count`th.
pub fn write_data(to: Address, from: Address, count: u16, packet: &[u8]) -> Vec<u8> {
    let mut b = begin(0x08, to, from, packet.len().saturating_add(16));
    b.extend(DATA);
    b.extend(count.to_le_bytes());
    b.extend([0, 0]);
    b.extend(IPV6.to_be_bytes());
    b.extend(packet);
    b
}

/// The data frame `bytes`, which is for a group, as a copy for the one node at `to`. The IPv6 packet
/// in it stays the group's. None where it isn't such a frame.
pub fn copy_for(bytes: &[u8], to: Address) -> Option<Vec<u8>> {
    let is = read(bytes).ok()?.is;
    let Is::Data(Data { packets, .. }) = is else {
        return None;
    };
    // An aggregate has further addresses inside, and is for one node.
    if bytes.first() != Some(&0x08) || !packets.first()?.0.is_group() || !to.is_one_node() {
        return None;
    }
    let mut copy = bytes.to_vec();
    copy.get_mut(4..10)?.copy_from_slice(&to.0);
    Some(copy)
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: Address = Address([2, 0, 0, 0, 0, 0xa]);
    const B: Address = Address([2, 0, 0, 0, 0, 0xb]);

    fn data(bytes: &[u8]) -> Data {
        match read(bytes).unwrap().is {
            Is::Data(d) => d,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_data_frame_is_the_published_bytes() {
        let packet = [0x60, 0, 0, 0, 0, 0, 59, 64];
        let frame = write_data(B, A, 0x0102, &packet);
        #[rustfmt::skip]
        let published = [
            0x08, 0, 0, 0,
            2, 0, 0, 0, 0, 0xb,
            2, 0, 0, 0, 0, 0xa,
            0x00, 0x25, 0x00, 0xff, 0x94, 0x73,
            0, 0,
            0xaa, 0xaa, 3, 0x00, 0x17, 0xf2, 8, 0,
            3, 4, 0x02, 0x01, 0, 0, 0x86, 0xdd,
            0x60, 0, 0, 0, 0, 0, 59, 64,
        ];
        assert_eq!(frame, published);
        let d = data(&frame);
        assert_eq!((d.from, d.packets), (A, vec![(B, packet.to_vec())]));
    }

    #[test]
    fn an_action_frame_reads_back_with_its_elements() {
        let mut body = begin_body(FULL);
        element::add(&mut body, element::VERSION, &[0x34, 1]);
        let frame = write_action(Address::ALL, A, &body);
        assert_eq!(&frame[24..32], [127, 0x00, 0x17, 0xf2, 8, 0x10, 3, 0]);
        let Is::Action(a) = read(&frame).unwrap().is else {
            panic!()
        };
        assert_eq!((a.from, a.kind, a.body), (A, FULL, &body[..]));
        assert_eq!(a.elements[0].value, [0x34, 1]);
    }

    #[test]
    fn both_sequences_change_together_for_an_eighty_mhz_offer() {
        use crate::clock::Clock;
        use crate::sequence::{Sequence, Slots};

        let vht = [0xb0, 1, 0, 0, 240, 255, 0, 0, 240, 255, 0, 0];
        let slots = Slots(0x7ff);
        let narrow = Sequence::one(149, slots);
        let mut ht = [0; 20];
        ht[5..15].copy_from_slice(&TWO_STREAMS);
        let make = |kind, timers: &Sequence, named: &Sequence, offer: &[u8], wide| {
            let mut body = begin_body(kind);
            element::add(&mut body, element::TIMERS, &Clock::timers(149, timers));
            element::add(&mut body, element::HT, offer);
            if wide {
                let mut value = vec![191, 12];
                value.extend(vht);
                element::add(&mut body, element::VHT, &value);
            }
            element::add(&mut body, 99, &[42]);
            let mut bytes = named.bytes();
            bytes.extend([0; 3]);
            element::add(&mut body, element::SEQUENCE, &bytes);
            write_action(Address::ALL, A, &body)
        };
        let mut wider = ht;
        wider[2] = 0x42;
        let whole = narrow.eighty().unwrap();
        for kind in [FULL, PERIODIC] {
            let mut original = make(kind, &narrow, &narrow, &ht, false);
            let mut expected = make(kind, &whole, &whole, &wider, true);
            for frame in [&mut original, &mut expected] {
                frame.extend([0; 2]);
            }
            assert_eq!(offer_eighty(&original, vht), Some(expected.clone()));
            assert_eq!(offer_eighty(&expected, vht), None);
            for cut in 0..original.len() - 2 {
                assert_eq!(offer_eighty(&original[..cut], vht), None);
            }
        }
        let different = Sequence::one(149, Slots(1));
        let mut mixed = narrow.channels();
        mixed[0] = 6;
        let mixed = Sequence::over(mixed);
        let mut one = ht;
        one[6] = 0;
        for other in [
            make(8, &narrow, &narrow, &ht, false),
            make(FULL, &narrow, &different, &ht, false),
            make(FULL, &mixed, &mixed, &ht, false),
            make(FULL, &narrow, &narrow, &ht, true),
            make(FULL, &narrow, &narrow, &one, false),
            make(FULL, &narrow, &narrow, &ht[..19], false),
        ] {
            assert_eq!(offer_eighty(&other, vht), None);
        }
        let original = make(FULL, &narrow, &narrow, &ht, false);
        for extra in [
            element::HT,
            element::SEQUENCE,
            element::TIMERS,
            element::VHT,
        ] {
            let mut twice = original.clone();
            element::add(&mut twice, extra, &ht);
            assert_eq!(offer_eighty(&twice, vht), None);
        }
        let mut full = original;
        let room = 24 + LONGEST_BODY - full.len() - 17 - element::HEAD;
        element::add(&mut full, 99, &vec![0; room]);
        assert_eq!(offer_eighty(&full, vht).unwrap().len(), 24 + LONGEST_BODY);
        full.push(0);
        assert_eq!(offer_eighty(&full, vht), None);
    }

    #[test]
    fn a_single_stream_offer_clears_only_the_second_ht_receive_mask() {
        let mut ht = [0_u8; 20];
        ht[..7].copy_from_slice(&[0, 0, 12, 0, 0, 255, 255]);
        let make = |kind, value: &[u8], extra| {
            let mut body = begin_body(kind);
            element::add(&mut body, 99, &ht);
            element::add(&mut body, element::HT, value);
            if let Some(tag) = extra {
                element::add(&mut body, tag, &ht);
            }
            element::add(&mut body, element::VERSION, &[0x34, 1]);
            write_action(Address::ALL, A, &body)
        };
        let change = |mut bytes: Vec<u8>| {
            offer_one_stream(&mut bytes);
            bytes
        };
        let mut single = ht;
        single[6] = 0;
        for kind in [PERIODIC, FULL] {
            let original = make(kind, &ht, None);
            let expected = make(kind, &single, None);
            assert_eq!(change(original.clone()), expected);
            assert_eq!(change(expected.clone()), expected);
            for cut in 0..original.len() {
                let part = original[..cut].to_vec();
                if read(&part).is_err() {
                    assert_eq!(change(part.clone()), part);
                }
            }
        }
        for bytes in [
            make(8, &ht, None),
            make(FULL, &ht, Some(element::HT)),
            make(FULL, &ht, Some(element::VHT)),
            make(FULL, &ht[..19], None),
            make(FULL, &[ht.as_slice(), &[0]].concat(), None),
            write_data(B, A, 1, &make(FULL, &ht, None)),
        ] {
            assert_eq!(change(bytes.clone()), bytes);
        }
        for i in [5, 6, 7, 8, 14] {
            let mut other = ht;
            other[i] ^= 1;
            let bytes = make(FULL, &other, None);
            assert_eq!(change(bytes.clone()), bytes);
        }
    }

    #[test]
    fn frames_that_are_not_the_link_s_are_left() {
        let frame = write_data(B, A, 0, &[0x60; 40]);
        assert!(read(&frame).is_ok());
        // Another network, a group as the sender, an access point's frame, an encrypted one, a
        // beacon.
        for (at, value) in [(16, 0x02), (10, 0x03), (1, 0x01), (1, 0x40), (0, 0x80)] {
            let mut f = frame.clone();
            f[at] = value;
            assert_eq!(read(&f), Err(Refused::NotTheLinks), "byte {at}");
        }
        assert_eq!(read(&frame[..23]), Err(Refused::NotTheLinks));
    }

    #[test]
    fn a_frame_sent_again_says_so() {
        let mut frame = write_data(B, A, 0, &[0x60; 40]);
        frame[22..24].copy_from_slice(&0x1230_u16.to_le_bytes());
        assert!(!read(&frame).unwrap().again);
        frame[1] = 0x08;
        let read = read(&frame).unwrap();
        assert_eq!((read.again, read.number), (true, 0x1230));
    }

    /// An aggregate of these packets for B.
    fn aggregate(packets: &[&[u8]]) -> Vec<u8> {
        let mut f = begin(0x88, B, A, 0);
        f.extend([0x80, 0]);
        for p in packets {
            while (f.len() - 26) % 4 != 0 {
                f.push(0);
            }
            let body = &write_data(B, A, 0, p)[24..];
            f.extend(B.0);
            f.extend(A.0);
            f.extend(u16::try_from(body.len()).unwrap().to_be_bytes());
            f.extend(body);
        }
        f
    }

    #[test]
    fn an_aggregate_gives_each_of_its_packets() {
        let packets: [&[u8]; 3] = [&[0x60; 41], &[0x60; 40], &[0x60; 43]];
        let got: Vec<_> = data(&aggregate(&packets))
            .packets
            .into_iter()
            .map(|(_, p)| p)
            .collect();
        assert_eq!(got, packets);
    }

    #[test]
    fn an_aggregate_is_taken_apart_into_frames_under_its_number() {
        let packets: [&[u8]; 3] = [&[0x60; 1499], &[0x60; 1500], &[0x60; 43]];
        let mut whole = aggregate(&packets);
        whole[1] = 0x08;
        whole[22] = 0x30;
        whole[24] |= 5;
        let frames = apart(&whole).unwrap();
        assert_eq!(frames.len(), 3);
        for (frame, packet) in frames.iter().zip(packets) {
            let got = read(frame).unwrap();
            assert_eq!((got.number, got.again), (0x30, true));
            assert_eq!(data(frame).packets, [(B, packet.to_vec())]);
            assert_eq!(frame[24], 5, "its priority");
        }
        // The second goes to a group.
        whole[26 + 1532..][..6].copy_from_slice(&[0x33, 0x33, 0, 0, 0, 0xfb]);
        let to_all = &data(&apart(&whole).unwrap()[1]).packets[0];
        assert!(to_all.0.is_group());
        for len in [0, 23, 25, 40, 1554, 1571, whole.len() - 1] {
            assert_eq!(apart(&whole[..len]), None, "{len}");
        }
        assert_eq!(apart(&frames[0]), None);
        assert_eq!(apart(&write_data(B, A, 0, packets[0])), None);
    }

    #[test]
    fn an_aggregate_of_too_many_is_refused() {
        let one: &[u8] = &[0x60; 40];
        assert_eq!(data(&aggregate(&vec![one; 128])).packets.len(), 128);
        assert_eq!(read(&aggregate(&vec![one; 129])), Err(Refused::Long));
    }

    /// A single QoS packet with an outer SNAP length, made independently of the reader.
    fn wrapped(ip: &[u8]) -> Vec<u8> {
        let inner = write_data(B, A, 9, ip);
        let mut f = begin(0x88, B, A, 0);
        f.extend([0, 0]); // QoS control
        f.extend([0xaa, 0xaa, 3, 0, 0, 0]);
        f.extend(u16::try_from(ip.len() + 16).unwrap().to_be_bytes());
        f.extend(&inner[24..]);
        f
    }

    #[test]
    fn a_mac_can_put_a_length_before_the_links_own_snap() {
        for (protocol, len) in [(6, 60), (17, 1497), (17, 1500)] {
            let mut ip = vec![0; len];
            ip[0] = 0x60;
            ip[4..6].copy_from_slice(&u16::try_from(len - 40).unwrap().to_be_bytes());
            ip[6] = protocol;
            let mut f = wrapped(&ip);
            f[1] = 8;
            f[22] = 0x30;
            let got = read(&f).unwrap();
            assert!(got.again);
            assert_eq!(got.number, 0x30);
            assert_eq!(data(&f).packets, [(B, ip.clone())]);
            f.drain(26..34);
            assert_eq!(data(&f).packets, [(B, ip)]);
        }
    }

    #[test]
    fn only_one_whole_length_header_on_a_single_qos_packet() {
        let mut ip = [0; 80];
        ip[0] = 0x60;
        ip[5] = 40;
        ip[6] = 17;
        let f = wrapped(&ip);
        for end in 0..f.len() {
            assert!(read(&f[..end]).is_err(), "cut at {end}");
        }
        // Protected, ordered, aggregated, wrong OUI, wrong outer length, wrong
        // inner SNAP or protocol, non-IPv6 payload, wrong IPv6 length.
        for at in [1, 24, 31, 32, 33, 34, 42, 46, 48, 50, 55] {
            let mut bad = f.clone();
            bad[at] ^= 0x80;
            assert!(read(&bad).is_err(), "byte {at}");
        }
        let mut protected = f.clone();
        protected[1] = 0x40;
        assert!(read(&protected).is_err());
        let mut nested = f.clone();
        nested.splice(26..26, [0xaa, 0xaa, 3, 0, 0, 0, 0, 104]);
        assert!(read(&nested).is_err());
        let mut plain = f;
        plain[0] = 8;
        plain.drain(24..26);
        assert!(read(&plain).is_err());
        assert_eq!(read(&wrapped(&[0; 1501])), Err(Refused::Long));
    }

    #[test]
    fn a_packet_that_is_not_ipv6_or_is_too_long_is_refused() {
        let mut f = write_data(B, A, 0, &[0x60; 40]);
        f[38] = 8;
        assert_eq!(read(&f), Err(Refused::Protocol));
        let mut f = write_data(B, A, 0, &[0x60; 40]);
        f[36] = 3;
        assert_eq!(read(&f), Err(Refused::Protocol), "the long header");
        assert_eq!(read(&write_data(B, A, 0, &[0; 1501])), Err(Refused::Long));
    }

    #[test]
    fn no_cut_frame_makes_the_reader_panic() {
        let mut body = begin_body(PERIODIC);
        element::add(&mut body, element::TIMERS, &[0; 73]);
        for frame in [
            write_action(Address::ALL, A, &body),
            write_data(B, A, 0, &[0x60; 40]),
            aggregate(&[&[0x60; 40], &[0x60; 41]]),
        ] {
            for len in 0..frame.len() {
                let _ = read(&frame[..len]);
            }
        }
    }

    #[test]
    fn a_group_s_data_can_go_to_one_node_alone() {
        let group = Address([0x33, 0x33, 0, 0, 0, 0xfb]);
        let packet = [&[0x60; 24][..], &[0xff, 2], &[0; 13], &[0xfb]].concat();
        let sent = write_data(group, A, 9, &packet);
        let copy = copy_for(&sent, B).unwrap();
        assert_eq!(copy, write_data(B, A, 9, &packet));
        assert_eq!(copy_for(&copy, B), None, "one node's already");
        assert_eq!(copy_for(&sent, group), None, "for a group again");
        let action = write_action(Address::ALL, A, &begin_body(0));
        assert_eq!(copy_for(&action, B), None, "a node's state");
        assert_eq!(copy_for(&sent[..30], B), None);
    }
}
