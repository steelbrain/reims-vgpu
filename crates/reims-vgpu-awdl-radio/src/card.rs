//! What a Wi-Fi card can do, as its driver says (include/uapi/linux/nl80211.h), and where on it
//! the link has a place beside the host's own connection.

use std::fmt;

use reims_vgpu_awdl::follow::MET;
use reims_vgpu_awdl::service::{Channels, Plan};

use crate::attributes::{number, read};
use crate::shown::{Band, Use, Width};

/// Attributes of a card's description and of an interface's.
pub mod attribute {
    #![allow(missing_docs, reason = "the names are the kernel's, NL80211_ATTR_*")]
    pub const WIPHY: u16 = 1;
    pub const IFINDEX: u16 = 3;
    pub const IFNAME: u16 = 4;
    pub const IFTYPE: u16 = 5;
    pub const MAC: u16 = 6;
    pub const WIPHY_BANDS: u16 = 22;
    pub const SUPPORTED_IFTYPES: u16 = 32;
    pub const WIPHY_FREQ: u16 = 38;
    pub const WIPHY_ANTENNA_AVAIL_TX: u16 = 113;
    pub const INTERFACE_COMBINATIONS: u16 = 120;
    pub const SSID: u16 = 52;
    pub const WDEV: u16 = 153;
    pub const CHANNEL_WIDTH: u16 = 159;
    pub const CENTER_FREQ1: u16 = 160;
    pub const CENTER_FREQ2: u16 = 161;
    pub const MLO_LINKS: u16 = 312;
}

/// The kinds of interface that matter here (NL80211_IFTYPE_*).
pub const STATION: u32 = 2;
/// One that hears everything, and sends what it is given.
pub const LISTENER: u32 = 6;
/// A Wi-Fi Direct group's access point.
pub const GROUP_OWNER: u32 = 9;

/// The link's meeting channels, by their frequencies, the first tried first. Every node is on
/// channel 6 once in 16 slots at least, and on the others where it may use them.
pub const MEETING: [(u8, u32); 3] = [(6, 2437), (44, 5220), (149, 5745)];

/// A card.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Card {
    /// Its number, which its name `phyN` has too unless it was renamed.
    pub number: u32,
    /// Which kinds of interface the kernel makes on it, a bit each. The kernel's own list of kinds
    /// that need nothing of the card is no such promise: it has the listener for every card, though
    /// a driver may keep it out, as Qualcomm's ath11k does for some, and none can be made then.
    kinds: u32,
    /// On how many channels at once it keeps a connection and a group owner; 0 for a card that
    /// can't have the two.
    pub channels: u32,
    /// The antennas it sends by, a bit each. None where its driver names none.
    pub antennas: u32,
    /// The bands it has channels in, of those a network may be on.
    pub bands: Vec<Band>,
    /// The frequencies it may start a group owner on, in MHz.
    free: Vec<u32>,
    /// Those it cannot use in any part of an 80 MHz channel.
    no_eighty: Vec<u32>,
    /// What it hears of 802.11n and 802.11ac, in the 2.4 GHz band and in the 5 GHz one.
    hears: [Hears; 2],
}

/// The two capability elements, restricted to features this link can use.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Hears {
    ht: [u8; 26],
    vht: [u8; 12],
}

impl Hears {
    /// The bits of 802.11n for 20 MHz. The kernel answers no request
    /// for a block's acknowledgement on a network other than its own.
    const HT: u16 = 0x83bd;
    /// And of 802.11ac, LDPC and STBC.
    const VHT: u32 = 0x0790;
    /// Support for 40 MHz and its short guard interval.
    const HT40: u8 = 0x42;
    /// The short guard interval at 80 MHz.
    const SGI80: u8 = 0x20;

    /// Only the service can tell if the connection is still wide at the
    /// time a frame goes out. The guest gets the 20 MHz capabilities.
    fn twenty(mut self) -> Hears {
        self.ht[0] &= !Self::HT40;
        self.vht[0] &= !Self::SGI80;
        self
    }

    /// The offer on the wide channel. Require two streams and the short
    /// guard intervals in both the HT and the VHT capabilities.
    #[cfg(any(target_os = "linux", test))]
    fn eighty(&self) -> Option<[u8; 12]> {
        let [ht, _, _, first, second, ..] = self.ht;
        let [bits, b, c, d, rx, rx_high, _, _, tx, tx_high, _, _] = self.vht;
        // Each stream has a two-bit entry. Three means unavailable.
        let two = |low: u8, high: u8| {
            high == 0xff && low & 0xf0 == 0xf0 && low & 3 != 3 && low & 12 != 12
        };
        if ht & Self::HT40 != Self::HT40
            || (first, second) != (255, 255)
            || bits & Self::SGI80 == 0
            || !two(rx, rx_high)
            || !two(tx, tx_high)
        {
            return None;
        }
        // Each of the first two streams takes MCS 0 through 7. Leave
        // the optional highest rates unspecified.
        Some([bits, b, c, d, 0xf0, 0xff, 0, 0, 0xf0, 0xff, 0, 0])
    }

    /// What is heard on both bands alike.
    fn and(&self, other: &Hears) -> Hears {
        let mut both = *self;
        let of = |a: &mut [u8], b: &[u8]| a.iter_mut().zip(b).for_each(|(a, b)| *a &= *b);
        of(&mut both.ht, &other.ht);
        of(&mut both.vht, &other.vht);
        both
    }

    /// Takes one of the driver's attributes of a band.
    fn take(&mut self, kind: u16, value: &[u8]) {
        let [a, b, _, ht @ .., _, _, _, _, _, _, _] = &mut self.ht;
        let [c, d, e, f, vht @ ..] = &mut self.vht;
        match (kind, value) {
            (3, value) if value.len() == ht.len() => {
                ht.copy_from_slice(value);
                // One rate is for 40 MHz alone.
                if let Some(wide) = ht.get_mut(4) {
                    *wide &= !1;
                }
            }
            (4, [x, y]) => {
                let mask = Self::HT | u16::from(Self::HT40);
                [*a, *b] = (u16::from_ne_bytes([*x, *y]) & mask).to_le_bytes();
            }
            (7, value) if value.len() == vht.len() => vht.copy_from_slice(value),
            (8, value) => {
                let bits = number(value).unwrap_or(0) & (Self::VHT | u32::from(Self::SGI80));
                [*c, *d, *e, *f] = bits.to_le_bytes();
            }
            _ => {}
        }
    }
}

/// A kind's bit in a set of kinds, which the driver gives as empty attributes.
fn kinds(value: &[u8]) -> u32 {
    read(value).fold(0, |all, (kind, _)| {
        all | 1_u32.checked_shl(kind.into()).unwrap_or(0)
    })
}

/// On how many channels one of the driver's combinations has a connection and a group owner at
/// once.
fn beside(combination: &[u8]) -> u32 {
    let (mut most, mut channels) = (0, 0);
    let mut limits = Vec::new();
    for (kind, value) in read(combination) {
        match kind {
            1 => limits.extend(read(value).map(|(_, limit)| {
                let (mut most, mut of) = (0, 0);
                for (kind, value) in read(limit) {
                    match kind {
                        1 => most = number(value).unwrap_or(0),
                        2 => of = kinds(value),
                        _ => {}
                    }
                }
                (most, of)
            })),
            2 => most = number(value).unwrap_or(0),
            4 => channels = number(value).unwrap_or(0),
            _ => {}
        }
    }
    // The two are in limits of their own, or take two places of one.
    let has = |of: u32, kind: u32| of >> kind & 1 != 0;
    let both = limits.iter().enumerate().any(|(n, (station, of))| {
        *station > 0
            && has(*of, STATION)
            && limits
                .iter()
                .enumerate()
                .any(|(m, (owner, of))| has(*of, GROUP_OWNER) && *owner > u32::from(n == m))
    });
    if both && most >= 2 { channels } else { 0 }
}

/// The frequencies in the driver's bands on which it may begin to send, and whether
/// the driver rules out an 80 MHz channel that includes the frequency.
fn free(bands: &[u8]) -> impl Iterator<Item = (u32, bool)> {
    read(bands)
        .flat_map(|(_, band)| read(band))
        .filter(|(kind, _)| *kind == 1)
        .flat_map(|(_, frequencies)| read(frequencies))
        .filter_map(|(_, frequency)| {
            let mut mhz = None;
            let mut no_eighty = false;
            for (kind, value) in read(frequency) {
                match kind {
                    1 => mhz = number(value),
                    // Off, only for listening, shared with radars, or no 20 MHz operation.
                    2 | 3 | 5 | 16 => return None,
                    11 => no_eighty = true,
                    _ => {}
                }
            }
            Some((mhz?, no_eighty))
        })
}

/// The channel that attributes of an interface or of one of its links describe: the frequency it is
/// known by, and those of the 20 MHz channels it is made of, that one among them.
fn channel(of: &[u8]) -> Option<(u32, Vec<u32>, Width)> {
    let (mut mhz, mut width, mut centers) = (None, None, Vec::new());
    let mut single = true;
    for (kind, value) in read(of) {
        match kind {
            attribute::WIPHY_FREQ => {
                single &= mhz.is_none();
                mhz = number(value);
                single &= mhz.is_some();
            }
            attribute::CHANNEL_WIDTH => {
                single &= width.is_none();
                width = number(value);
                single &= width.is_some();
            }
            // The second is that of a channel in two halves of 80 MHz.
            attribute::CENTER_FREQ1 | attribute::CENTER_FREQ2 => {
                let center = number(value);
                single &= kind == attribute::CENTER_FREQ1 && centers.is_empty() && center.is_some();
                centers.extend(center);
            }
            _ => {}
        }
    }
    let mhz = mhz?;
    // Half of the width, or of one of the two halves (NL80211_CHAN_WIDTH_*).
    let half = match width.unwrap_or(0) {
        2 => 20,
        3 | 4 => 40,
        5 => 80,
        13 => 160,
        _ => 0,
    };
    let part = |center: u32| {
        let (from, to) = (center.saturating_sub(half), center.saturating_add(half));
        (from.saturating_add(10)..to).step_by(20)
    };
    let reported = match (single, width, &centers[..]) {
        (true, Some(0 | 1), []) => Width::Twenty,
        (true, Some(0 | 1), [center]) if *center == mhz => Width::Twenty,
        (true, Some(3), [center]) => Width::Eighty(*center),
        _ => Width::Other,
    };
    let mut parts: Vec<u32> = centers.into_iter().flat_map(part).collect();
    if !parts.contains(&mhz) {
        parts.push(mhz);
    }
    Some((mhz, parts, reported))
}

impl Card {
    /// For tests: one that is on as many `channels` at once, and may begin to send on those of `free`.
    #[cfg(test)]
    pub fn made_up(channels: u32, free: &[u32]) -> Card {
        Card {
            channels,
            free: free.to_vec(),
            ..Card::default()
        }
    }

    /// Takes one message of the kernel's list of cards into `cards`. A card comes in several.
    pub fn take(cards: &mut Vec<Card>, message: &[u8]) {
        let find = |wanted: u16| read(message).find(|(kind, _)| *kind == wanted);
        let Some(card) = find(attribute::WIPHY).and_then(|(_, value)| number(value)) else {
            return;
        };
        let at = cards.iter().position(|c| c.number == card);
        let at = at.unwrap_or_else(|| {
            cards.push(Card {
                number: card,
                ..Card::default()
            });
            cards.len().saturating_sub(1)
        });
        let Some(card) = cards.get_mut(at) else {
            return;
        };
        for (kind, value) in read(message) {
            match kind {
                attribute::SUPPORTED_IFTYPES => card.kinds |= kinds(value),
                attribute::INTERFACE_COMBINATIONS => {
                    let most = read(value).map(|(_, c)| beside(c)).max();
                    card.channels = card.channels.max(most.unwrap_or(0));
                }
                attribute::WIPHY_ANTENNA_AVAIL_TX => {
                    card.antennas = number(value).unwrap_or(0);
                }
                attribute::WIPHY_BANDS => {
                    for (mhz, no_eighty) in free(value) {
                        card.free.push(mhz);
                        if no_eighty {
                            card.no_eighty.push(mhz);
                        }
                    }
                    for (band, value) in read(value) {
                        // Those of `enum nl80211_band`. A card comes in several messages.
                        let its = match band {
                            0 => Some(Band::Two),
                            1 => Some(Band::Five),
                            3 => Some(Band::Six),
                            _ => None,
                        };
                        card.bands
                            .extend(its.filter(|its| !card.bands.contains(its)));
                        if let Some(hears) = card.hears.get_mut(usize::from(band)) {
                            read(value).for_each(|(kind, value)| hears.take(kind, value));
                        }
                    }
                }
                _ => {}
            }
        }
    }

    /// Has the link start none on the channel at `mhz`.
    pub fn leave_out(&mut self, mhz: u32) {
        self.free.retain(|free| *free != mhz);
    }

    fn has(&self, kind: u32) -> bool {
        self.kinds >> kind & 1 != 0
    }

    /// Why it can't have a group owner and a listener beside a connection, where it can't.
    fn lacks(&self) -> Option<No> {
        if !self.has(GROUP_OWNER) || self.channels == 0 {
            Some(No::Card)
        } else if !self.has(LISTENER) {
            Some(No::Listener)
        } else {
            None
        }
    }
}

/// The name of a network. No log and no file gets it.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct Name(pub Vec<u8>);

impl fmt::Debug for Name {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(if self.0.is_empty() { "none" } else { "one" })
    }
}

/// An interface of a card's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Interface {
    /// Its number, None for one no program sees.
    pub index: Option<u32>,
    /// Its name.
    pub name: String,
    /// Its kind.
    pub kind: u32,
    /// Its card's number.
    pub card: u32,
    /// The kernel's own number of it, which a program sees of each: the higher, the younger it is among
    /// its card's.
    pub device: u64,
    /// The frequencies it is on, in MHz: none for a station with no connection.
    pub on: Vec<u32>,
    /// The 20 MHz channels those are made of, each with the one it is a part of before it.
    pub parts: Vec<(u32, u32)>,
    /// The width the kernel reports for a single channel.
    pub width: Width,
    /// The network it is on, or that it makes.
    pub network: Name,
}

impl Interface {
    /// The one in a message of the kernel's list of interfaces.
    pub fn read(message: &[u8]) -> Option<Interface> {
        let mut i = Interface {
            index: None,
            name: String::new(),
            kind: 0,
            card: u32::MAX,
            device: 0,
            on: Vec::new(),
            parts: Vec::new(),
            width: Width::Other,
            network: Name::default(),
        };
        // A connection over several links has a channel for each.
        let links = read(message).filter(|(kind, _)| *kind == attribute::MLO_LINKS);
        let links = links.flat_map(|(_, links)| read(links).map(|(_, link)| link));
        for (mhz, parts, width) in links.chain([message]).filter_map(channel) {
            i.width = width;
            i.on.push(mhz);
            i.parts.extend(parts.into_iter().map(|part| (mhz, part)));
        }
        for (kind, value) in read(message) {
            match kind {
                attribute::MLO_LINKS => i.width = Width::Other,
                attribute::WIPHY => i.card = number(value)?,
                attribute::IFINDEX => i.index = number(value),
                attribute::IFNAME => {
                    let name = value.split(|b| *b == 0).next().unwrap_or_default();
                    i.name = String::from_utf8_lossy(name).into_owned();
                }
                attribute::IFTYPE => i.kind = number(value)?,
                attribute::WDEV => i.device = u64::from_ne_bytes(value.try_into().ok()?),
                attribute::SSID => i.network = Name(value.into()),
                _ => {}
            }
        }
        (i.card != u32::MAX).then_some(i)
    }
}

/// Why the link has no place on a card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum No {
    /// It has none now: the card's one channel is the host's connection's, or is kept for it.
    Now,
    /// The card, or its driver, can't have a group owner beside a connection.
    Card,
    /// Its driver allows no listener.
    Listener,
    /// The rules for the place the computer is in, as the driver has them, let it start nothing on
    /// any of the link's meeting channels.
    Channels,
}

impl std::fmt::Display for No {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            No::Now => "the Wi-Fi card has one channel, and the computer's connection needs it",
            No::Card => "the Wi-Fi card's driver has no second link beside a connection",
            No::Listener => "the Wi-Fi card's driver doesn't let programs listen to other devices",
            No::Channels => "the Wi-Fi card may start no link on channel 6, 44 or 149",
        })
    }
}

/// Whether `card`'s other `interfaces` have it on `mhz` already.
fn connected(card: &Card, interfaces: &[Interface], mhz: u32) -> bool {
    (interfaces.iter())
        .filter(|i| i.card == card.number && i.kind != LISTENER)
        .any(|i| i.on.contains(&mhz))
}

/// How the computer uses `card` itself, by its other `interfaces`: it has a connection or a hotspot
/// there, or is about to. Nothing for one it doesn't use.
pub fn uses(card: &Card, interfaces: &[Interface]) -> Vec<Use> {
    let its = (interfaces.iter()).filter(|i| i.card == card.number && i.kind != LISTENER);
    let of = |i: &Interface| {
        let connection = i.kind == STATION;
        let width = i.width;
        let on = i.on.iter().map(move |&mhz| Use {
            connection,
            mhz,
            width,
        });
        on.collect::<Vec<_>>()
    };
    its.flat_map(of).collect()
}

/// Whether `card` sends what a program gives the listener, beside the card's other `interfaces`, on
/// the channel at `mhz`. The kernel drops each such frame without a word where the card may not
/// begin to send (net/mac80211/tx.c, `ieee80211_monitor_start_xmit`). It asks that of every part of
/// the channel the card is on, and that is as wide as the widest of the interfaces there has it: a
/// connection of 80 MHz takes three neighbours in.
pub fn carries(card: &Card, interfaces: &[Interface], mhz: u32) -> bool {
    let mut there = (interfaces.iter()).filter(|i| i.card == card.number && i.kind != LISTENER);
    card.free.contains(&mhz)
        && there.all(|i| {
            let wide = matches!(i.width, Width::Eighty(_));
            let mut parts = i.parts.iter().filter(|(of, _)| *of == mhz);
            parts.all(|(_, part)| {
                card.free.contains(part) && !(wide && card.no_eighty.contains(part))
            })
        })
}

/// What the receiver can advertise on 149 while a single station keeps
/// all four parts of the 80 MHz channel open. Check the live interfaces
/// on every offer. The station can narrow without changing its primary.
#[cfg(any(target_os = "linux", test))]
pub(crate) fn eighty(card: &Card, interfaces: &[Interface]) -> Option<[u8; 12]> {
    let mut active = interfaces
        .iter()
        .filter(|i| i.card == card.number && i.kind != LISTENER && !i.on.is_empty());
    let station = active.next()?;
    let parts = [5745, 5765, 5785, 5805].map(|part| (5745, part));
    if active.next().is_some()
        || station.kind != STATION
        || station.on != [5745]
        || station.width != Width::Eighty(5775)
        || station.parts != parts
        || !carries(card, interfaces, 5745)
    {
        return None;
    }

    let [_, fast] = card.hears;
    fast.eighty()
}

/// The channel on which `card` may begin to send, and still sends nothing of the link's, as one of
/// its other `interfaces` is there on a wider one ([`carries`]): the host's own connection's, where
/// the link would be on it else, or a meeting channel.
pub fn too_wide(card: &Card, interfaces: &[Interface]) -> Option<u8> {
    let of = |i: &&Interface| i.card == card.number && i.kind == STATION;
    let on = interfaces.iter().filter(of).flat_map(|i| &i.on);
    let its = on.filter_map(|mhz| Some((number_of(*mhz)?, *mhz)));
    its.chain(MEETING)
        .find(|(_, mhz)| card.free.contains(mhz) && !carries(card, interfaces, *mhz))
        .map(|(channel, _)| channel)
}

/// Why the link leaves out a channel that it could be on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeftOut {
    /// The channel is as wide as the host's connection has it ([`too_wide`]).
    Wide,
    /// The card said there of no frame that it went out, or that it didn't.
    Silent,
}

impl LeftOut {
    /// A sentence for the host's user, with the channel's number.
    pub fn says(self, channel: u8) -> String {
        match self {
            LeftOut::Wide => format!(
                "It stays off channel {channel}, where the computer is connected: the connection \
                 takes neighbouring channels in, and the rules for this place let the card only \
                 listen on one of them."
            ),
            LeftOut::Silent => format!(
                "It stays off channel {channel} until the computer's connection changes: the card \
                 gave no sign there that it sent anything."
            ),
        }
    }
}

/// The host's connections on `card`.
pub fn connections(card: &Card, interfaces: &[Interface]) -> Vec<Interface> {
    let of = |i: &&Interface| i.card == card.number && i.kind == STATION && !i.on.is_empty();
    interfaces.iter().filter(of).cloned().collect()
}

/// The meeting channels that `card` may start on and is heard on beside its other `interfaces`, of
/// those a guest told of `channels` plans for.
fn free_of(
    card: &Card,
    interfaces: &[Interface],
    channels: Channels,
) -> impl Iterator<Item = (u8, u32)> + Clone {
    let told = MEETING.iter().copied();
    told.filter(move |(channel, mhz)| channels.has(*channel) && carries(card, interfaces, *mhz))
}

/// The channel, by its number and frequency, the link starts on on `card` beside its other
/// `interfaces`, for a guest that was told of `channels`. It is the connection's own where that is a
/// channel that Macs visit ([`MET`]) and the link's frames go out on it ([`carries`]), as the
/// card then need not divide its time, and else channel 6, where every node comes by too. A card of
/// one channel shares any meeting channel, as it can have no other.
///
/// # Errors
/// Why there is none.
pub fn place(card: &Card, interfaces: &[Interface], channels: Channels) -> Result<(u8, u32), No> {
    if let Some(no) = card.lacks() {
        return Err(no);
    }
    let mut free = free_of(card, interfaces, channels);
    let shares = |channel: u8| card.channels == 1 || MET.contains(&channel);
    let shared =
        (free.clone()).find(|(channel, mhz)| shares(*channel) && connected(card, interfaces, *mhz));
    match (shared, card.channels) {
        (Some(place), _) => Ok(place),
        (None, 1) => Err(No::Now),
        (None, _) => free.next().ok_or(No::Channels),
    }
}

/// The number of the channel at `mhz` where the link's sequences can name it: one of the 2.4 GHz
/// band, or of the 5 GHz band where no radar is. The 6 GHz band has the same numbers over again.
fn number_of(mhz: u32) -> Option<u8> {
    let first = match mhz {
        2412..=2472 => 2407,
        5180..=5240 | 5745..=5805 => 5000,
        _ => return None,
    };
    let above = mhz.saturating_sub(first);
    (above % 5 == 0)
        .then(|| u8::try_from(above / 5).ok())
        .flatten()
}

/// The channel, by its number and frequency, of the host's own connection on `card`, where the
/// link's frames go out on it ([`carries`]) and its nodes can name it.
pub fn own(card: &Card, interfaces: &[Interface]) -> Option<(u8, u32)> {
    let of = |i: &&Interface| i.card == card.number && i.kind == STATION;
    let mut on = interfaces.iter().filter(of).flat_map(|i| &i.on);
    on.find(|mhz| carries(card, interfaces, **mhz) && number_of(**mhz).is_some())
        .and_then(|mhz| Some((number_of(*mhz)?, *mhz)))
}

/// The channels the link may be on in turn where it starts on the one at `mhz`, each by its number
/// and frequency: the host's own connection's ([`own`]), and every meeting channel the guest was
/// told of on which the card may begin to send, by its driver's word. None that is off, for
/// listening alone or shared with radars is among them. There is no other where the link starts on
/// the connection's channel, or the card has one. Where that is 149 it may still have to look
/// elsewhere, as nodes don't meet there in every country (`follow.rs` in reims-vgpu-awdl).
pub fn others(
    card: &Card,
    interfaces: &[Interface],
    channels: Channels,
    mhz: u32,
) -> Vec<(u8, u32)> {
    if card.channels < 2 || connected(card, interfaces, mhz) && mhz != MEETING[2].1 {
        return Vec::new();
    }
    let mut all: Vec<_> = own(card, interfaces).into_iter().collect();
    for place in free_of(card, interfaces, channels) {
        if !all.contains(&place) {
            all.push(place);
        }
    }
    all
}

/// The channels of a session that the link may go to beside those, by number and frequency, where it
/// started on the one at `mhz`: `plan`'s, which are of the two sides' networks. The host needs none of
/// its own there.
pub fn planned(card: &Card, interfaces: &[Interface], plan: &[u8], mhz: u32) -> Vec<(u8, u32)> {
    if card.channels < 2 || connected(card, interfaces, mhz) {
        return Vec::new();
    }
    let mut all: Vec<(u8, u32)> = Vec::new();
    for channel in plan {
        let of = |base: u32| base.saturating_add(u32::from(*channel).saturating_mul(5));
        let at = [2407, 5000].map(of);
        let at = at.iter().find(|mhz| number_of(**mhz) == Some(*channel));
        if let Some(mhz) = at.filter(|mhz| carries(card, interfaces, **mhz))
            && !all.contains(&(*channel, *mhz))
        {
            all.push((*channel, *mhz));
        }
    }
    all
}

/// Why macOS isn't offered a session for AirPlay on a card that can carry the link ([`sessions`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoSessions {
    /// The card may start nothing on channel 149.
    No149,
    /// The host is on another channel.
    Channel,
    /// The host is on several channels at once: a hotspot beside its connection, or a connection
    /// over several.
    Several,
}

impl std::fmt::Display for NoSessions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            NoSessions::No149 => {
                "the card can't start a link on channel 149 here, by the rules for this place as its \
                 driver has them"
            }
            NoSessions::Channel => {
                "the computer's Wi-Fi is on a channel other than 149, and the card has to stay on 149 \
                 for it. Disconnect the computer from Wi-Fi before you start the VM"
            }
            NoSessions::Several => {
                "the computer's Wi-Fi is on several channels at once, as with a hotspot beside its \
                 connection, and the card has to stay on channel 149 for it"
            }
        })
    }
}

/// Whether the link on `card` can carry a session as macOS has for AirPlay: a stream that stops at no
/// time for long. The card has to stay on channel 149 for that, whatever network macOS is on itself:
/// where the link may be there, and no other interface of the card's is on another channel, as the
/// host's connection or its hotspot there takes part of the card's time.
///
/// # Errors
/// Why not.
pub fn sessions(card: &Card, interfaces: &[Interface]) -> Result<(), NoSessions> {
    let there = (interfaces.iter()).filter(|i| i.card == card.number && i.kind != LISTENER);
    let mut on: Vec<u32> = there.flat_map(|i| i.on.iter().copied()).collect();
    on.sort_unstable();
    on.dedup();
    match on[..] {
        [] | [5745] if carries(card, interfaces, 5745) => Ok(()),
        [] | [5745] => Err(NoSessions::No149),
        [_] => Err(NoSessions::Channel),
        _ => Err(NoSessions::Several),
    }
}

/// What a guest that starts now is to plan for on `card`: every meeting channel on which the card may
/// begin to send. A guest is told once, and the computer goes from network to network meanwhile, so it
/// is not told less beside a connection. Where the link stands is the service's alone ([`place`]),
/// and the frames for the other nodes say that ([`reims_vgpu_awdl::template`]).
///
/// It is told [`Channels::SOLO`] where the link has a place and can carry a session ([`sessions`]).
pub fn plan(card: &Card, interfaces: &[Interface]) -> Plan {
    let told = match place(card, interfaces, Channels::ALL) {
        Ok(_) | Err(No::Now) => &MEETING[..],
        Err(_) => &[],
    };
    let told = told.iter().filter(|(_, mhz)| card.free.contains(mhz));
    let all: Vec<u8> = told.map(|(channel, _)| *channel).collect();
    let channels = (all.iter()).fold(Channels::default(), |c, n| {
        Channels(c.0 | Channels::of(*n).0)
    });
    let solo = !all.is_empty() && sessions(card, interfaces).is_ok();
    let [slow, fast] = card.hears;
    let hears = match (all.contains(&6), channels == Channels::default()) {
        (_, true) => slow,
        (true, false) => slow.and(&fast),
        (false, false) => fast,
    }
    .twenty();
    Plan {
        channels: if solo {
            Channels(channels.0 | Channels::SOLO.0)
        } else {
            channels
        },
        ht: hears.ht,
        vht: hears.vht,
    }
}

/// Whether the link still has its place at `mhz` on `card`: not on a card of one channel whose
/// connection went to another, or ended, as it may come back on any.
pub fn keeps(card: &Card, interfaces: &[Interface], mhz: u32) -> bool {
    card.channels > 1
        || (interfaces.iter())
            .any(|i| i.card == card.number && i.kind == STATION && i.on.contains(&mhz))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attributes::Attributes;

    fn set(kinds: &[u32]) -> Attributes {
        (kinds.iter()).fold(Attributes::default(), |a, k| a.with(*k as u16, &[]))
    }

    fn limit(most: u32, kinds: &[u32]) -> Attributes {
        Attributes::default().number(1, most).nest(2, &set(kinds))
    }

    fn combination(limits: &[Attributes], most: u32, channels: u32) -> Attributes {
        let limits = (limits.iter().zip(1..)).fold(Attributes::default(), |a, (l, n)| a.nest(n, l));
        let a = Attributes::default().nest(1, &limits);
        a.number(2, most).number(4, channels)
    }

    /// The channels a guest is told of, without the word on sessions.
    fn meets_on(card: &Card, there: &[Interface]) -> Channels {
        Channels(plan(card, there).channels.0 & !Channels::SOLO.0)
    }

    fn frequency(mhz: u32, flags: &[u16]) -> Attributes {
        let a = Attributes::default().number(1, mhz);
        flags.iter().fold(a, |a, f| a.with(*f, &[]))
    }

    /// A card as its driver describes it, whose driver leaves the listener in its list, where the
    /// kernel has put it.
    fn card(kinds: &[u32], combinations: &[Attributes], frequencies: &[Attributes]) -> Card {
        described(&[kinds, &[LISTENER]].concat(), combinations, frequencies)
    }

    /// A card as the kernel describes it, in the two messages it may take, with the listener in the
    /// kernel's own list in any case.
    fn described(kinds: &[u32], combinations: &[Attributes], frequencies: &[Attributes]) -> Card {
        let list = |of: &[Attributes]| {
            (of.iter().zip(0..)).fold(Attributes::default(), |a, (o, n)| a.nest(n, o))
        };
        let a = Attributes::default()
            .number(1, 3)
            .nest(32, &set(kinds))
            .nest(120, &list(combinations));
        let band = Attributes::default().nest(1, &list(frequencies));
        let b = Attributes::default()
            .number(1, 3)
            .nest(121, &set(&[LISTENER]))
            .nest(22, &Attributes::default().nest(0, &band));
        let mut cards = Vec::new();
        Card::take(&mut cards, a.bytes());
        Card::take(&mut cards, b.bytes());
        assert_eq!(cards.len(), 1);
        cards.remove(0)
    }

    #[test]
    fn the_computer_uses_a_card_by_a_connection_or_a_hotspot_on_any_band() {
        let card = card(&[STATION], &[], &[]);
        let of = |of: u32, kind: u32, on: &[u32]| Interface {
            index: Some(2),
            name: "x".into(),
            kind,
            card: of,
            device: 0,
            on: on.to_vec(),
            parts: Vec::new(),
            width: Width::Other,
            network: Name::default(),
        };
        let own = card.number;
        for on in [&[2437][..], &[5220], &[6295], &[5180, 6295]] {
            let uses = uses(&card, &[of(own, STATION, on)]);
            assert!(uses.iter().all(|u| u.connection), "{on:?}");
            assert!(uses.iter().map(|u| u.mhz).eq(on.iter().copied()), "{on:?}");
        }
        let hotspot = uses(&card, &[of(own, STATION, &[]), of(own, 3, &[2412])]);
        let connection = false;
        let mhz = 2412;
        assert_eq!(
            hotspot,
            [Use {
                connection,
                mhz,
                width: Width::Other
            }]
        );
        // No connection, another card's, and a program that listens.
        for none in [
            &[][..],
            &[of(own, STATION, &[])],
            &[of(own + 1, STATION, &[6295])],
            &[of(own, LISTENER, &[6295])],
        ] {
            assert_eq!(uses(&card, none), [], "{none:?}");
        }
    }

    fn two_channels() -> Card {
        let together = [
            limit(1, &[STATION]),
            limit(1, &[3, GROUP_OWNER, 8]),
            limit(1, &[10]),
        ];
        card(
            &[STATION, 3, GROUP_OWNER],
            &[
                combination(&together, 3, 2),
                combination(&together[..1], 1, 3),
            ],
            &[
                frequency(2437, &[]),
                frequency(5220, &[]),
                frequency(5745, &[3]),
            ],
        )
    }

    fn interface(kind: u32, on: &[u32]) -> Interface {
        Interface {
            index: Some(4),
            name: "w".into(),
            kind,
            card: 3,
            device: 0,
            on: on.into(),
            parts: on.iter().map(|mhz| (*mhz, *mhz)).collect(),
            width: Width::Other,
            network: Name::default(),
        }
    }

    /// An interface on the channel at `mhz` of the width `kind` (NL80211_CHAN_WIDTH_*), whose
    /// middle, or the middles of its two halves, are at `centers`, as the kernel describes it.
    fn wide(kind: u32, mhz: u32, centers: &[u32]) -> Interface {
        let message = Attributes::default()
            .number(1, 3)
            .number(5, STATION)
            .number(38, mhz)
            .number(159, kind);
        let message = (centers.iter().zip(160..)).fold(message, |a, (c, n)| a.number(n, *c));
        Interface::read(message.bytes()).unwrap()
    }

    #[test]
    fn an_eighty_mhz_offer_needs_the_whole_channel_and_both_streams() {
        let all = [5745, 5765, 5785, 5805];
        let station = wide(3, 5745, &[5775]);
        let mut card = Card::made_up(2, &all);
        card.number = station.card;
        let mut fast = Hears::default();
        fast.ht[..5].copy_from_slice(&[0xef, 1, 0, 255, 255]);
        fast.vht = [0xb0, 1, 0, 0, 250, 255, 1, 0, 245, 255, 2, 0];
        card.hears[1] = fast;
        let here = std::slice::from_ref(&station);
        let offer = [0xb0, 1, 0, 0, 240, 255, 0, 0, 240, 255, 0, 0];
        assert_eq!(eighty(&card, here), Some(offer));
        assert_eq!(eighty(&card, &[]), None);
        assert_eq!(eighty(&card, &[station.clone(), station.clone()]), None);
        for mhz in all {
            let mut denied = card.clone();
            denied.no_eighty.push(mhz);
            assert_eq!(eighty(&denied, here), None);
            denied.no_eighty.clear();
            denied.free.retain(|n| *n != mhz);
            assert_eq!(eighty(&denied, here), None);
        }
        for other in [
            wide(1, 5745, &[5745]),
            wide(3, 5765, &[5775]),
            wide(3, 5745, &[5795]),
            wide(5, 5745, &[5815]),
            Interface {
                kind: GROUP_OWNER,
                ..station.clone()
            },
            Interface {
                parts: Vec::new(),
                ..station.clone()
            },
        ] {
            assert_eq!(eighty(&card, &[other]), None);
        }
        for (at, mask) in [(0, 2), (0, 64), (3, 1), (4, 1)] {
            let mut one = card.clone();
            one.hears[1].ht[at] &= !mask;
            assert_eq!(eighty(&one, here), None);
        }
        for (at, mask) in [(0, 0x20), (5, 1), (9, 1)] {
            let mut other = card.clone();
            other.hears[1].vht[at] &= !mask;
            assert_eq!(eighty(&other, here), None);
        }
        for at in [4, 8] {
            for mcs in [0xff, 0xfc, 0xf3, 0xe0] {
                let mut one = card.clone();
                one.hears[1].vht[at] = mcs;
                assert_eq!(eighty(&one, here), None);
            }
        }
    }

    #[test]
    fn the_ax200_can_share_a_single_eighty_mhz_channel_with_149_as_its_primary() {
        use crate::shown::{AX200, beside};

        let card = card(&[STATION], &[], &[]);
        let shares = |on: Interface, mhz| beside(AX200, &uses(&card, &[on]), mhz);
        let on = wide(3, 5745, &[5775]);
        assert!(shares(on.clone(), 5745), "149 at 80 MHz");
        assert!(!shares(on.clone(), 2437));
        assert!(!beside(AX200, &uses(&card, &[on.clone(), on]), 5745));
        for (primary, middle) in [(2437, 2467), (5765, 5775), (5745, 5715), (6695, 6725)] {
            assert!(!shares(wide(3, primary, &[middle]), primary));
        }
        for width in [2, 4, 5, 13, 99] {
            assert!(!shares(wide(width, 5745, &[5775]), 5745));
        }
        assert!(!shares(wide(3, 5745, &[]), 5745));
        assert!(!shares(wide(3, 5745, &[5775, 5210]), 5745));
        let absent = Attributes::default()
            .number(1, 3)
            .number(5, STATION)
            .number(38, 5745)
            .number(160, 5775);
        assert!(!shares(Interface::read(absent.bytes()).unwrap(), 5745));
        let single = || {
            Attributes::default()
                .number(1, 3)
                .number(5, STATION)
                .number(38, 5745)
                .number(159, 3)
                .number(160, 5775)
        };
        assert!(shares(Interface::read(single().bytes()).unwrap(), 5745));
        for extra in [
            single().number(attribute::WIPHY_FREQ, 5745),
            single().number(attribute::CHANNEL_WIDTH, 3),
            single().number(attribute::CENTER_FREQ1, 5775),
            single().number(attribute::CENTER_FREQ2, 5775),
            single().nest(
                attribute::MLO_LINKS,
                &Attributes::default().nest(1, &single()),
            ),
        ] {
            assert!(!shares(Interface::read(extra.bytes()).unwrap(), 5745));
        }
    }

    #[test]
    fn sharing_an_eighty_mhz_connection_needs_permission_on_all_four_channels() {
        let home = [wide(3, 5745, &[5775])];
        let parts = [5745, 5765, 5785, 5805];
        let permits = |except, flag| {
            let flags = [flag];
            let all = parts.map(|mhz| frequency(mhz, if mhz == except { &flags } else { &[] }));
            carries(&card(&[STATION], &[], &all), &home, 5745)
        };
        assert!(permits(0, 3));
        for mhz in parts {
            for flag in [2, 3, 5, 11, 16] {
                assert!(!permits(mhz, flag), "{mhz} MHz, flag {flag}");
            }
        }
        let narrow = card(&[STATION], &[], &[frequency(5745, &[11])]);
        assert!(carries(&narrow, &[wide(1, 5745, &[5745])], 5745));
    }

    #[test]
    fn only_an_explicit_twenty_mhz_channel_counts_as_twenty() {
        for width in [0, 1] {
            assert_eq!(wide(width, 2437, &[2437]).width, Width::Twenty);
        }
        for width in [2, 3, 5, 13, 99] {
            assert_eq!(wide(width, 2437, &[]).width, Width::Other);
        }
        let message = Attributes::default().number(1, 3).number(38, 2437);
        assert_eq!(
            Interface::read(message.bytes()).unwrap().width,
            Width::Other
        );
    }

    #[test]
    fn a_card_says_which_antennas_it_sends_by() {
        let of = |a: Attributes| {
            let mut cards = Vec::new();
            Card::take(&mut cards, a.bytes());
            cards.remove(0).antennas
        };
        let none = Attributes::default().number(1, 3);
        assert_eq!(of(none.clone()), 0);
        // By one, though it hears by two.
        assert_eq!(of(none.number(113, 1).number(114, 3)), 1);
    }

    #[test]
    fn a_card_with_two_channels_takes_the_connection_s_or_channel_6() {
        let card = two_channels();
        assert_eq!(card.channels, 2);
        let on = |mhz| [interface(STATION, &[mhz])];
        let told = |channels, mhz| place(&card, &on(mhz), channels).map(|(c, _)| c);
        // The driver may only listen on 149, so no guest is told of that.
        for (mhz, starts) in [(2437, 6), (5180, 6), (5220, 6), (5745, 6)] {
            assert_eq!(meets_on(&card, &on(mhz)), Channels::C44, "{mhz}");
            assert_eq!(told(Channels::C44, mhz), Ok(starts), "{mhz}");
            assert_eq!(told(Channels::ALL, mhz), Ok(starts), "{mhz}");
            // A guest that plans for channel 6 alone.
            assert_eq!(told(Channels::default(), mhz), Ok(6), "{mhz}");
        }
        assert_eq!(meets_on(&card, &[]), Channels::C44);
        assert!(keeps(&card, &on(5180), 2437));
    }

    #[test]
    fn a_session_s_channels_are_those_of_its_plan_that_the_card_may_start_on() {
        let kinds = [STATION, GROUP_OWNER];
        let both = [limit(2, &kinds)];
        let all = [2437, 5180, 5785].map(|mhz| frequency(mhz, &[]));
        let not = [frequency(5745, &[3]), frequency(5500, &[5])];
        let of = |channels| {
            let combination = combination(&both, 2, channels);
            card(&kinds, &[combination], &[&all[..], &not].concat())
        };
        let card = of(2);
        // Two networks', 149 where the card may only listen, a radar's, and none.
        let plan = [149, 149, 36, 36, 157, 157, 100, 0];
        let may = [(36, 5180), (157, 5785)];
        assert_eq!(planned(&card, &[], &plan, 2437), may);
        assert_eq!(planned(&card, &[], &[6, 6, 149], 2437), [(6, 2437)]);
        // A link on the connection's channel stays there, and so does one on a card with one channel.
        let there = [interface(STATION, &[5180])];
        assert!(planned(&card, &there, &plan, 5180).is_empty());
        assert_eq!(planned(&card, &there, &plan, 2437), may);
        assert!(planned(&of(1), &[], &plan, 2437).is_empty());
    }

    #[test]
    fn a_guest_is_told_of_a_session_on_one_channel_where_the_card_can_stay_on_149() {
        let kinds = [STATION, GROUP_OWNER];
        let both = [limit(2, &kinds)];
        let with = |flags: &[u16]| {
            let all = MEETING.map(|(c, mhz)| frequency(mhz, if c == 149 { flags } else { &[] }));
            card(&kinds, &[combination(&both, 2, 2)], &all)
        };
        let solo = |card: &Card, on: &[u32]| plan(card, &[interface(STATION, on)]).channels.solo();
        let free = with(&[]);
        assert!(plan(&free, &[]).channels.solo() && solo(&free, &[]) && solo(&free, &[5745]));
        // The host's connection takes the card away from there.
        for mhz in [2437, 5180, 5785] {
            assert!(!solo(&free, &[mhz]), "{mhz}");
            let there = [interface(STATION, &[mhz])];
            assert_eq!(sessions(&free, &there), Err(NoSessions::Channel));
        }
        // And so does its hotspot, but not another card's.
        let mut hotspot = interface(3, &[2437]);
        assert!(
            !plan(&free, &[interface(STATION, &[]), hotspot.clone()])
                .channels
                .solo()
        );
        let beside = [interface(STATION, &[5745]), hotspot.clone()];
        assert_eq!(sessions(&free, &beside), Err(NoSessions::Several));
        hotspot.card = 4;
        assert!(plan(&free, &[hotspot]).channels.solo());
        // The card may only listen on 149.
        let some = with(&[3]);
        assert!(!solo(&some, &[]));
        assert_eq!(sessions(&some, &[]), Err(NoSessions::No149));
    }

    #[test]
    fn the_link_goes_only_where_the_card_may_begin_to_send() {
        let on = |mhz| [interface(STATION, &[mhz])];
        let kinds = [STATION, GROUP_OWNER];
        let both = [limit(2, &kinds)];
        let of = |channels: u32, flags: [&[u16]; 3]| {
            let all = MEETING.iter().zip(flags);
            let all: Vec<_> = all.map(|((_, mhz), f)| frequency(*mhz, f)).collect();
            card(&kinds, &[combination(&both, 2, channels)], &all)
        };
        let numbers = |all: Vec<(u8, u32)>| all.into_iter().map(|(c, _)| c).collect::<Vec<_>>();
        let may = |card: &Card, mhz| numbers(others(card, &on(mhz), Channels::ALL, 2437));
        let free = of(2, [&[], &[], &[]]);
        assert_eq!(may(&free, 5180), [6, 44, 149]);
        let some = others(&free, &on(5180), Channels::C149, 2437);
        assert_eq!(numbers(some), [6, 149]);
        // Off, for listening alone, and shared with radars.
        for flag in [2, 3, 5] {
            assert_eq!(may(&of(2, [&[], &[], &[flag]]), 5180), [6, 44]);
            assert_eq!(may(&of(2, [&[], &[flag], &[]]), 5180), [6, 149]);
        }
    }

    #[test]
    fn the_host_s_own_channel_comes_first_where_the_card_may_begin_to_send_there() {
        let kinds = [STATION, GROUP_OWNER];
        let one = |mhz: u32, flags: &[u16]| {
            let both = combination(&[limit(2, &kinds)], 2, 2);
            card(
                &kinds,
                &[both],
                &[frequency(2437, &[]), frequency(mhz, flags)],
            )
        };
        let may = |card: &Card, mhz| {
            let there = [interface(STATION, &[mhz])];
            others(card, &there, Channels::ALL, 2437)
        };
        let six = (6, 2437);
        for (channel, mhz) in [(1, 2412), (36, 5180), (48, 5240), (157, 5785), (161, 5805)] {
            assert_eq!(may(&one(mhz, &[]), mhz), [(channel, mhz), six]);
            for flag in [2, 3, 5] {
                assert_eq!(may(&one(mhz, &[flag]), mhz), [six], "{mhz} {flag}");
            }
        }
        // What is among radars, and what the 6 GHz band calls 1.
        for mhz in [2484, 5260, 5500, 5825, 5955] {
            assert_eq!(may(&one(mhz, &[]), mhz), [six], "{mhz}");
        }
        // Another card's connection, or none, names no channel.
        let mut there = interface(STATION, &[5180]);
        there.card = 4;
        assert_eq!(own(&one(5180, &[]), &[there]), None);
        assert_eq!(own(&one(5180, &[]), &[interface(STATION, &[])]), None);
        assert_eq!(
            own(&one(5180, &[]), &[interface(GROUP_OWNER, &[5180])]),
            None
        );
    }

    #[test]
    fn the_radio_never_leaves_the_channel_of_the_host_s_own_connection() {
        let kinds = [STATION, GROUP_OWNER];
        let all: Vec<_> = MEETING
            .iter()
            .map(|(_, mhz)| frequency(*mhz, &[]))
            .collect();
        for channels in [1, 2] {
            let combination = combination(&[limit(2, &kinds)], 2, channels);
            let card = card(&kinds, &[combination], &all);
            for (channel, mhz) in MEETING {
                // Two channels at once, and one where Macs are in no slot: the link is elsewhere.
                if channels == 2 && channel == 44 {
                    continue;
                }
                let there = [interface(STATION, &[mhz])];
                assert_eq!(place(&card, &there, Channels::ALL), Ok((channel, mhz)));
                // But that it may look elsewhere from 149, once, where it hears nobody (`follow.rs`).
                let looks = channels == 2 && channel == 149;
                let may = others(&card, &there, Channels::ALL, mhz);
                assert_eq!(may.is_empty(), !looks, "{may:?}");
                // Its guest is told of the others too, for the network the computer joins next.
                assert_eq!(meets_on(&card, &there), Channels::ALL);
            }
        }
    }

    /// A guest is told once, as its VM starts, and the computer changes networks meanwhile.
    #[test]
    fn the_link_follows_the_connection_to_whatever_channel_the_guest_was_told_beside() {
        let kinds = [STATION, GROUP_OWNER];
        let all = MEETING.map(|(_, mhz)| frequency(mhz, &[]));
        for channels in [1, 2] {
            let combination = combination(&[limit(2, &kinds)], 2, channels);
            let card = card(&kinds, &[combination], &all);
            for (_, first) in MEETING {
                let told = plan(&card, &[interface(STATION, &[first])]).channels;
                for (channel, mhz) in MEETING {
                    let later = [interface(STATION, &[mhz])];
                    let at = place(&card, &later, told);
                    // Beside a connection on 44 a card of two channels starts on 6.
                    let on = if channels == 2 && channel == 44 {
                        MEETING[0]
                    } else {
                        (channel, mhz)
                    };
                    assert_eq!(at, Ok(on), "{channels}: {first}, then {mhz}");
                }
            }
        }
    }

    #[test]
    fn a_link_beside_a_connection_on_44_starts_where_macs_come_by() {
        let kinds = [STATION, GROUP_OWNER];
        let all: Vec<_> = MEETING
            .iter()
            .map(|(_, mhz)| frequency(*mhz, &[]))
            .collect();
        let card = card(&kinds, &[combination(&[limit(2, &kinds)], 2, 2)], &all);
        let there = [interface(STATION, &[5220])];
        assert_eq!(place(&card, &there, Channels::ALL), Ok((6, 2437)));
        let may = others(&card, &there, Channels::ALL, 2437);
        assert_eq!(may, [(44, 5220), (6, 2437), (149, 5745)]);
        // So a guest is told of all of them.
        assert_eq!(meets_on(&card, &there), Channels::ALL);
    }

    #[test]
    fn an_interface_reads_with_the_20_mhz_channels_its_own_is_made_of() {
        let parts = |kind, mhz, centers: &[u32]| {
            let i = wide(kind, mhz, centers);
            assert!(i.on == [mhz] && i.parts.iter().all(|(of, _)| *of == mhz));
            i.parts
                .into_iter()
                .map(|(_, part)| part)
                .collect::<Vec<_>>()
        };
        for narrow in [0, 1] {
            assert_eq!(parts(narrow, 5220, &[5220]), [5220]);
        }
        assert_eq!(parts(2, 5220, &[5230]), [5220, 5240]);
        assert_eq!(parts(2, 2437, &[2427]), [2417, 2437]);
        assert_eq!(parts(3, 5220, &[5210]), [5180, 5200, 5220, 5240]);
        let halves = [5180, 5200, 5220, 5240, 5745, 5765, 5785, 5805];
        assert_eq!(parts(4, 5220, &[5210, 5775]), halves);
        let all = parts(5, 5220, &[5250]);
        assert_eq!((all.len(), all[0], all[7]), (8, 5180, 5320));
        assert_eq!(parts(13, 6115, &[6105]).len(), 16);
        // One the kernel says less of.
        assert_eq!(parts(3, 5220, &[]), [5220]);
    }

    /// The rules of a place, as its driver has them, by which the card may begin to send on 44 and
    /// only listen on its neighbours (measured on a card far from home), and a wide connection there:
    /// the kernel lets the group owner start on 44 and drops every frame the listener sends.
    #[test]
    fn the_link_stays_off_a_connection_s_channel_that_takes_a_neighbour_in_it_may_only_listen_on() {
        let kinds = [STATION, GROUP_OWNER];
        let of = |channels: u32, neighbour: &[u16]| {
            let mut all: Vec<_> = [2437, 5220, 5240, 5745, 5765, 5785, 5805]
                .iter()
                .map(|mhz| frequency(*mhz, &[]))
                .collect();
            all.extend([5180, 5200].map(|mhz| frequency(mhz, neighbour)));
            card(
                &kinds,
                &[combination(&[limit(2, &kinds)], 2, channels)],
                &all,
            )
        };
        let told = |card: &Card, there: &Interface| {
            let there = std::slice::from_ref(there);
            let channel = place(card, there, Channels::ALL);
            (
                channel.map(|(c, _)| c),
                meets_on(card, there),
                too_wide(card, there),
            )
        };
        let on_44 = [
            wide(1, 5220, &[5220]),
            wide(2, 5220, &[5230]),
            wide(3, 5220, &[5210]),
        ];
        // Off, for listening alone, and shared with radars.
        for flag in [2, 3, 5] {
            let card = of(2, &[flag]);
            for good in &on_44[..2] {
                assert_eq!(told(&card, good), (Ok(6), Channels::ALL, None));
                let alone = (Ok(44), Channels::ALL, None);
                assert_eq!(told(&of(1, &[flag]), good), alone);
            }
            let kept = (Ok(6), Channels::ALL, Some(44));
            assert_eq!(told(&card, &on_44[2]), kept);
            assert!(!carries(&card, &on_44[2..], 5220));
            // With a card of one channel there is no other for now.
            let one = (Err(No::Now), Channels::ALL, Some(44));
            assert_eq!(told(&of(1, &[flag]), &on_44[2]), one);
            // Beside a connection on another channel the link's own is 20 MHz wide.
            let beside = wide(3, 5240, &[5210]);
            assert_eq!(told(&card, &beside), (Ok(6), Channels::ALL, Some(48)));
            assert_eq!(own(&card, &[beside]), None);
        }
        assert_eq!(told(&of(1, &[]), &on_44[2]), (Ok(44), Channels::ALL, None));
        // A connection of 160 MHz takes the radars' channels in.
        let radars = wide(5, 5220, &[5250]);
        assert_eq!(told(&of(2, &[]), &radars), (Ok(6), Channels::ALL, Some(44)));
        let on_48 = |kind, center| wide(kind, 5240, &[center]);
        let its = |there: Interface| own(&of(2, &[]), &[there]);
        assert_eq!(its(on_48(3, 5210)), Some((48, 5240)));
        assert_eq!(its(on_48(5, 5250)), None);
        assert_eq!(too_wide(&of(2, &[]), &[on_48(5, 5250)]), Some(48));
        // The listener is on no channel of its own.
        let mut listener = on_44[2].clone();
        listener.kind = LISTENER;
        assert!(carries(&of(2, &[3]), &[listener], 5220));
    }

    #[test]
    fn a_channel_the_card_was_silent_on_is_left_out() {
        let mut card = two_channels();
        let there = [interface(STATION, &[5220])];
        let may = |card: &Card| others(card, &there, Channels::ALL, 2437);
        assert_eq!(may(&card), [(44, 5220), (6, 2437)]);
        card.leave_out(5220);
        assert_eq!(may(&card), [(6, 2437)]);
        assert_eq!(place(&card, &there, Channels::ALL), Ok((6, 2437)));
        assert_eq!(plan(&card, &there).channels, Channels::default());
        assert_eq!(too_wide(&card, &there), None);
        let off = Interface {
            card: 4,
            device: 0,
            ..there[0].clone()
        };
        let all = [there[0].clone(), interface(STATION, &[]), off];
        assert_eq!(connections(&card, &all), there);
    }

    #[test]
    fn a_guest_is_told_what_the_card_hears_in_the_channel_s_band_at_20_mhz() {
        let band = |n: u8| {
            Attributes::default()
                .with(3, &[&[0xff, 0xff, 0, 0, 1][..], &[n; 11]].concat())
                .with(4, &0xffff_u16.to_ne_bytes())
                .with(7, &[n; 8])
                .number(8, u32::MAX)
        };
        let bands = Attributes::default().nest(0, &band(5)).nest(1, &band(6));
        let message = Attributes::default().number(1, 3).nest(22, &bands);
        let mut cards = vec![two_channels()];
        Card::take(&mut cards, message.bytes());
        let six = Attributes::default().nest(2, &band(0)).nest(3, &band(0));
        let bands = |cards: &[Card]| cards[0].bands.clone();
        assert_eq!(bands(&cards), [Band::Two, Band::Five]);
        let mut wider = cards.clone();
        let message = Attributes::default().number(1, 3).nest(22, &six);
        Card::take(&mut wider, message.bytes());
        assert_eq!(bands(&wider), [Band::Two, Band::Five, Band::Six]);
        let card = cards.remove(0);
        let without = |mhz: u32| {
            let mut card = card.clone();
            card.leave_out(mhz);
            card
        };
        // Told of both bands, what it hears on either, whichever the computer is on now.
        for (card, on, n) in [
            (&card, 2437, 5 & 6),
            (&card, 5180, 5 & 6),
            (&card, 5220, 5 & 6),
            (&without(5220), 2437, 5),
            (&without(2437), 5220, 6),
        ] {
            let Plan { ht, vht, .. } = plan(card, &[interface(STATION, &[on])]);
            assert_eq!(ht[..8], [0xbd, 0x83, 0, 0xff, 0xff, 0, 0, 0]);
            assert_eq!(ht[8..], [&[n; 11][..], &[0; 7]].concat());
            assert_eq!(vht, [0x90, 7, 0, 0, n, n, n, n, n, n, n, n]);
        }
        let none = plan(&two_channels(), &[]);
        assert_eq!((none.ht, none.vht), ([0; 26], [0; 12]));
    }

    #[test]
    fn a_card_with_one_channel_follows_the_connection() {
        let together = [limit(2, &[STATION, GROUP_OWNER])];
        let card = card(
            &[STATION, GROUP_OWNER],
            &[combination(&together, 2, 1)],
            &[frequency(2437, &[])],
        );
        assert_eq!(card.channels, 1);
        let on = |on: &[u32]| [interface(STATION, on)];
        assert_eq!(place(&card, &on(&[2437]), Channels::ALL), Ok((6, 2437)));
        assert_eq!(place(&card, &on(&[2412]), Channels::ALL), Err(No::Now));
        assert_eq!(place(&card, &on(&[]), Channels::ALL), Err(No::Now));
        assert_eq!(plan(&card, &on(&[2412])).channels, Channels::default());
        assert!(keeps(&card, &on(&[2437]), 2437));
        assert!(!keeps(&card, &on(&[]), 2437));
        // The link's own group owner on the channel doesn't count as the connection.
        assert!(!keeps(&card, &[interface(GROUP_OWNER, &[2437])], 2437));
    }

    #[test]
    fn a_card_that_can_not_have_both_is_told() {
        let one = [combination(&[limit(1, &[STATION, GROUP_OWNER])], 1, 1)];
        let all = [frequency(2437, &[])];
        let of = |kinds: &[u32], c: &[Attributes]| place(&card(kinds, c, &all), &[], Channels::ALL);
        assert_eq!(of(&[STATION, GROUP_OWNER], &one), Err(No::Card));
        assert_eq!(of(&[STATION, GROUP_OWNER], &[]), Err(No::Card));
        let two = [combination(&[limit(2, &[STATION, GROUP_OWNER])], 2, 2)];
        assert_eq!(of(&[STATION], &two), Err(No::Card));
        let off = card(
            &[STATION, GROUP_OWNER],
            &two,
            &[frequency(2437, &[2]), frequency(5220, &[5])],
        );
        assert_eq!(place(&off, &[], Channels::ALL), Err(No::Channels));
    }

    /// A WCN6855 as ath11k describes it (its mac.c and core.c): a group owner beside a connection
    /// on two channels, and the listener taken out of the driver's list alone. The kernel answers a
    /// wish for one there with EOPNOTSUPP.
    #[test]
    fn a_card_whose_driver_keeps_the_listener_out_is_told_so() {
        let limits = [
            limit(2, &[STATION]),
            limit(16, &[3, 8, GROUP_OWNER]),
            limit(1, &[10]),
        ];
        let kinds = [STATION, 3, 4, 8, GROUP_OWNER, 10];
        let combinations = [combination(&limits, 16, 1), combination(&limits, 4, 2)];
        let frequencies = [frequency(2437, &[]), frequency(5220, &[])];
        let qualcomm = described(&kinds, &combinations, &frequencies);
        assert_eq!(qualcomm.channels, 2);
        assert_eq!(place(&qualcomm, &[], Channels::ALL), Err(No::Listener));
        // The same card with a driver that lets the listener be.
        let other = card(&kinds, &combinations, &frequencies);
        assert_eq!(place(&other, &[], Channels::ALL), Ok((6, 2437)));
    }

    #[test]
    fn an_interface_reads_with_each_channel_it_is_on() {
        let link = |mhz| Attributes::default().number(38, mhz);
        let links = Attributes::default()
            .nest(1, &link(2437))
            .nest(2, &link(5220));
        let message = Attributes::default()
            .number(3, 9)
            .with(4, b"wlan0\0")
            .number(1, 3)
            .number(5, STATION)
            .with(153, &(3_u64 << 32 | 12).to_ne_bytes())
            .nest(312, &links);
        let i = Interface::read(message.bytes()).unwrap();
        assert_eq!((i.index, &*i.name, i.card), (Some(9), "wlan0", 3));
        assert_eq!(i.device, 3 << 32 | 12);
        assert_eq!(i.on, [2437, 5220]);
        assert_eq!(Interface::read(link(1).bytes()), None);
    }

    /// The kernel lists devices that no program sees as an interface too, by their card, their kind and a
    /// number of their own (net/wireless/nl80211.c, `nl80211_send_iface`). NetworkManager has one made on
    /// most cards, and a list with one of them is no broken one.
    #[test]
    fn a_device_that_is_no_interface_reads_with_none_of_its_numbers() {
        // For Wi-Fi Direct, and for the neighbours' own networks.
        for kind in [10, 12] {
            let device = 3_u64 << 32 | 2;
            let message = Attributes::default()
                .number(1, 3)
                .number(5, kind)
                .with(153, &device.to_ne_bytes())
                .with(6, &[2; 6]);
            let i = Interface::read(message.bytes()).unwrap();
            assert_eq!((i.index, i.card, i.kind), (None, 3, kind));
            assert!(i.name.is_empty() && i.on.is_empty());
        }
    }
}
