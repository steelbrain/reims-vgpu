//! What macOS is told of an access point, from its beacon as Windows passes it on. An access point
//! may send anything: what does not hold together is left out, and nothing is read past its end.
//!
//! - The width is what the network runs at now, told as the block around its primary channel;
//!   on 2.4 GHz and at 320 MHz as `host::block` says.
//! - WPA is told as WPA2, whose key is made the same way, and Enhanced Open as open, which asks for
//!   no key either. WEP and enterprise networks have none that macOS could ask for: a scan leaves
//!   them out, but for the one the host is on, which is told as WPA2 so that it has its lock.

use super::super::host::{block, channel, coding};
use super::super::{Band, Generation, Name, Network, Quality, Security};
use super::calls::{Link, Point};

// The elements' numbers, IEEE Std 802.11-2020, 9.4.2.1, 802.11ax-2021 and 802.11be-2024.
const HT_CAPABILITIES: u8 = 45;
const RSN: u8 = 48;
const HT_OPERATION: u8 = 61;
const VHT_CAPABILITIES: u8 = 191;
const VHT_OPERATION: u8 = 192;
const VENDOR: u8 = 221;
/// The number that has the element's own in its first byte.
const EXTENSION: u8 = 255;
const HE_CAPABILITIES: u8 = 35;
const HE_OPERATION: u8 = 36;
const EHT_OPERATION: u8 = 106;
const EHT_CAPABILITIES: u8 = 108;

// DOT11_PHY_TYPE.
const PHY_HT: i32 = 7;
const PHY_VHT: i32 = 8;
const PHY_HE: i32 = 10;
const PHY_EHT: i32 = 11;
// DOT11_AUTH_ALGORITHM.
const AUTH_OPEN: i32 = 1;
const AUTH_WPA3: i32 = 9;
const AUTH_OWE: i32 = 10;

/// The elements of a beacon: each one's number and what it holds, up to the first that is cut off.
fn elements(mut bytes: &[u8]) -> impl Iterator<Item = (u8, &[u8])> {
    std::iter::from_fn(move || {
        let [number, length, rest @ ..] = bytes else {
            return None;
        };
        let (held, rest) = rest.split_at_checked(usize::from(*length))?;
        bytes = rest;
        Some((*number, held))
    })
}

/// The ways a network lets a station in that a new profile is made by.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(super) struct Ways {
    /// WPA2 with a shared key.
    pub(super) wpa2: bool,
    /// The first WPA with one: with AES where it has that, else with TKIP.
    pub(super) wpa: Option<Cipher>,
    /// WPA3 with a password.
    pub(super) sae: bool,
    /// Enhanced Open.
    pub(super) owe: bool,
    /// Some other way, a user's own login among them.
    pub(super) other: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Cipher {
    Aes,
    Tkip,
}

/// A cipher, or a way in: whose number it is, by the OUI, and the number.
type Suite = ([u8; 3], u8);

/// The suites of a list behind its count, and what follows it.
fn suites(bytes: &[u8]) -> Option<(Vec<Suite>, &[u8])> {
    let (count, rest) = bytes.split_first_chunk::<2>()?;
    let (list, rest) = rest.split_at_checked(usize::from(u16::from_le_bytes(*count)) * 4)?;
    let suites = list.as_chunks::<4>().0.iter();
    let suites = suites.map(|[a, b, c, kind]| ([*a, *b, *c], *kind));
    Some((suites.collect(), rest))
}

/// The pairwise ciphers and the ways in, of an element from its version on.
fn offer(element: &[u8]) -> Option<(Vec<Suite>, Vec<Suite>)> {
    // The version, and the group's cipher.
    let (_, rest) = element.split_at_checked(6)?;
    let (ciphers, rest) = suites(rest)?;
    let (ways, _) = suites(rest)?;
    Some((ciphers, ways))
}

fn ways(point: &Point) -> Ways {
    const IEEE: [u8; 3] = [0x00, 0x0f, 0xac];
    const MICROSOFT: [u8; 3] = [0x00, 0x50, 0xf2];
    const WPA: [u8; 4] = [0x00, 0x50, 0xf2, 1];
    let mut found = Ways::default();
    let mut secured = false;
    for (number, held) in elements(&point.elements) {
        match number {
            RSN => {
                secured = true;
                // What an element leaves out is 802.1X with AES (9.4.2.24.1).
                let offered = offer(held).map_or_else(Vec::new, |(_, ways)| ways);
                for way in offered {
                    match way {
                        // With a shared key, over fast transitions, and with SHA-256.
                        (IEEE, 2 | 4 | 6) => found.wpa2 = true,
                        // By a password, over fast transitions, and both with longer hashes.
                        (IEEE, 8 | 9 | 24 | 25) => found.sae = true,
                        (IEEE, 18) => found.owe = true,
                        _ => found.other = true,
                    }
                }
            }
            VENDOR if held.starts_with(&WPA) => {
                secured = true;
                let (ciphers, offered) = offer(&held[4..]).unwrap_or_default();
                if offered.contains(&(MICROSOFT, 2)) {
                    let aes = ciphers.contains(&(MICROSOFT, 4));
                    found.wpa = Some(if aes { Cipher::Aes } else { Cipher::Tkip });
                } else {
                    found.other = true;
                }
            }
            _ => {}
        }
    }
    // WEP says no more than that frames are encrypted.
    found.other |= secured && found == Ways::default() || !secured && point.privacy;
    found
}

/// How a network admits a station; None for one that macOS cannot ask the key of.
fn security(ways: Ways) -> Option<Security> {
    match (ways.wpa2 || ways.wpa.is_some(), ways.sae) {
        (true, true) => Some(Security::Wpa2Wpa3),
        (true, false) => Some(Security::Wpa2),
        (false, true) => Some(Security::Wpa3),
        (false, false) => (ways.owe || !ways.other).then_some(Security::Open),
    }
}

/// The width in MHz of what the elements say the network runs at now.
fn width(point: &Point) -> i64 {
    // Two halves of a block: 8 channel numbers apart they are one of 160 MHz.
    let halves = |first: u8, second: u8| {
        if first.abs_diff(second) == 8 { 160 } else { 80 }
    };
    let mut width = 20;
    for (number, held) in elements(&point.elements) {
        let told = match (number, held) {
            // A second channel above or below, and leave to use it.
            (HT_OPERATION, [_, bits, ..]) if bits & 3 != 0 && bits & 4 != 0 => 40,
            (VHT_OPERATION, [1, first, second, ..]) => halves(*first, *second),
            (VHT_OPERATION, [2, ..]) => 160,
            (VHT_OPERATION, [3, ..]) => 80,
            (EXTENSION, [HE_OPERATION, held @ ..]) => six(held).unwrap_or(20),
            // Its parameters' first bit: the width is told here; then 4 bytes of rates.
            (EXTENSION, [EHT_OPERATION, bits, _, _, _, _, control, ..]) if bits & 1 != 0 => {
                20 << (control & 7).min(4)
            }
            _ => continue,
        };
        width = width.max(told);
    }
    width
}

/// The width on 6 GHz, by the HE Operation element, which has it behind what its bits say is there.
fn six(held: &[u8]) -> Option<i64> {
    let (parameters, rest) = held.split_first_chunk::<3>()?;
    let bits = u32::from_le_bytes([parameters[0], parameters[1], parameters[2], 0]);
    let set = |bit: u32| bits >> bit & 1 != 0;
    if !set(17) {
        return None;
    }
    // The BSS color and the rates; the VHT part; the highest co-hosted address.
    let before = 3 + if set(14) { 3 } else { 0 } + usize::from(set(15));
    let control = rest.get(before + 1)?;
    Some(20 << (control & 3))
}

fn generation(point: &Point) -> Generation {
    let told = elements(&point.elements).filter_map(|(number, held)| match (number, held) {
        (HT_CAPABILITIES, _) => Some(Generation::N),
        (VHT_CAPABILITIES, _) => Some(Generation::Ac),
        (EXTENSION, [HE_CAPABILITIES, ..]) => Some(Generation::Ax),
        (EXTENSION, [EHT_CAPABILITIES, ..]) => Some(Generation::Be),
        _ => None,
    });
    told.max().unwrap_or(Generation::Legacy)
}

/// dBm as this crate has it.
pub(super) fn dbm(signal: i32) -> i16 {
    signal.clamp(-120, 0) as i16
}

/// An access point as macOS is told of it.
pub(super) struct Heard {
    pub(super) network: Network,
    /// Whether macOS can ask for what opens it.
    pub(super) offered: bool,
    pub(super) ways: Ways,
}

/// The access point `point`; None for one on a channel no Wi-Fi band here has.
pub(super) fn heard(point: &Point) -> Option<Heard> {
    let (band, channel) = channel(i64::from(point.khz / 1000))?;
    let (width, center) = block(band, channel, width(point));
    let ways = ways(point);
    let security = security(ways);
    Some(Heard {
        network: Network {
            name: Name::new(&point.name)?,
            bssid: point.bssid,
            band,
            channel,
            center,
            width,
            signal: dbm(point.signal),
            noise: 0,
            beacon_interval: point.beacon,
            security: security.unwrap_or(Security::Wpa2),
            generation: generation(point),
        },
        offered: security.is_some(),
        ways,
    })
}

/// The network of a connection whose access point is not among those heard, from what Windows says
/// of the connection itself: `number` is its channel's. One that 6 GHz has in common with another
/// band is told on that one.
pub(super) fn unheard(link: &Link, number: u32) -> Option<Network> {
    let channel = u8::try_from(number).ok().filter(|number| *number != 0)?;
    let band = match channel {
        ..=14 => Band::Two,
        149..=177 => Band::Five,
        // Below those 5 GHz has every fourth from 36 on, and 6 GHz every fourth from 1 on.
        _ if channel % 4 == 1 => Band::Six,
        _ => Band::Five,
    };
    Some(Network {
        name: Name::new(&link.name)?,
        bssid: link.bssid,
        band,
        channel,
        center: channel,
        width: 20,
        signal: percent(link.signal),
        noise: 0,
        beacon_interval: 100,
        security: match link.auth {
            AUTH_OPEN | AUTH_OWE => Security::Open,
            AUTH_WPA3 => Security::Wpa3,
            _ => Security::Wpa2,
        },
        generation: of_phy(link.phy),
    })
}

fn of_phy(phy: i32) -> Generation {
    match phy {
        PHY_HT => Generation::N,
        PHY_VHT => Generation::Ac,
        PHY_HE => Generation::Ax,
        PHY_EHT => Generation::Be,
        _ => Generation::Legacy,
    }
}

/// dBm of the percent `WLAN_ASSOCIATION_ATTRIBUTES` has: 0 for -100 dBm, 100 for -50, and a
/// straight line between.
fn percent(signal: u32) -> i16 {
    signal.min(100) as i16 / 2 - 100
}

/// How the link to `network` does. Windows gives the rates and none of what they are made of, so
/// that is the one of the fewest streams which reaches the rate sent at.
pub(super) fn quality(network: &Network, link: &Link) -> Quality {
    // A link is no newer than what it is to; and a radio may not say what it is.
    let generation = match of_phy(link.phy) {
        Generation::Legacy => network.generation,
        phy => phy.min(network.generation),
    };
    let (mcs, streams) = coding(generation, network.width, link.transmit_kbps);
    Quality {
        transmit_kbps: link.transmit_kbps,
        receive_kbps: link.receive_kbps,
        signal: percent(link.signal),
        noise: network.noise,
        width: network.width,
        generation,
        mcs,
        streams,
        short_guard: generation != Generation::Legacy,
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::calls::Mode;
    use super::*;

    pub(crate) fn element(number: u8, held: &[u8]) -> Vec<u8> {
        [&[number, held.len() as u8][..], held].concat()
    }

    /// An RSN element with AES and these ways in, of the IEEE's own.
    pub(crate) fn rsn(ways: &[u8]) -> Vec<u8> {
        let mut held = vec![1, 0, 0, 0x0f, 0xac, 4, 1, 0, 0, 0x0f, 0xac, 4];
        held.extend([ways.len() as u8, 0]);
        for way in ways {
            held.extend([0, 0x0f, 0xac, *way]);
        }
        held.extend([0, 0]);
        element(RSN, &held)
    }

    /// A WPA element with a shared key and this cipher.
    pub(crate) fn wpa(cipher: u8) -> Vec<u8> {
        let ms = [0, 0x50, 0xf2];
        let mut held = [&ms[..], &[1, 1, 0], &ms, &[2, 1, 0], &ms, &[cipher, 1, 0]].concat();
        held.extend([0, 0x50, 0xf2, 2]);
        element(VENDOR, &held)
    }

    pub(crate) fn point(name: &str, last: u8, privacy: bool, elements: &[Vec<u8>]) -> Point {
        Point {
            name: name.into(),
            bssid: [2, 0, 0x5e, 0, 0, last],
            signal: -52,
            beacon: 100,
            privacy,
            khz: 5_180_000,
            elements: elements.concat(),
        }
    }

    fn admitted(privacy: bool, elements: &[Vec<u8>]) -> Option<Security> {
        security(ways(&point("x", 1, privacy, elements)))
    }

    #[test]
    fn security_by_the_beacon() {
        assert!(admitted(false, &[]) == Some(Security::Open));
        assert!(admitted(true, &[]).is_none(), "WEP");
        for (ways, told) in [
            (&[2][..], Some(Security::Wpa2)),
            (&[6, 4], Some(Security::Wpa2)),
            (&[8], Some(Security::Wpa3)),
            (&[9, 24], Some(Security::Wpa3)),
            (&[2, 8], Some(Security::Wpa2Wpa3)),
            (&[18], Some(Security::Open)),
            (&[1], None),
            (&[1, 2], Some(Security::Wpa2)),
            (&[12], None),
            (&[], None),
        ] {
            assert!(admitted(true, &[rsn(ways)]) == told, "{ways:?}");
        }
        assert!(admitted(true, &[wpa(2)]) == Some(Security::Wpa2), "WPA");
        assert!(admitted(true, &[wpa(2), rsn(&[2, 8])]) == Some(Security::Wpa2Wpa3));
        // An element that leaves its lists out means a user's own login.
        assert!(admitted(true, &[element(RSN, &[1, 0])]).is_none());
        let of = |elements: &[Vec<u8>]| ways(&point("x", 1, true, elements)).wpa;
        assert_eq!(of(&[wpa(2)]), Some(Cipher::Tkip));
        assert_eq!(of(&[wpa(4)]), Some(Cipher::Aes));
    }

    #[test]
    fn width_and_generation_by_the_beacon() {
        let ht = |bits| element(HT_OPERATION, &[36, bits, 0, 0, 0]);
        let vht = |held: &[u8]| element(VHT_OPERATION, held);
        // Six bytes in front of the 6 GHz part, and that part with this control byte.
        let he = |control| {
            let held = [HE_OPERATION, 0, 0, 2, 0, 0, 0, 37, control, 0, 0, 0];
            element(EXTENSION, &held)
        };
        let he_behind_vht = |control| {
            let held = [
                HE_OPERATION,
                0,
                0xc0,
                2,
                0,
                0,
                0,
                1,
                42,
                0,
                9,
                37,
                control,
                0,
                0,
                0,
            ];
            element(EXTENSION, &held)
        };
        let eht = |control| element(EXTENSION, &[EHT_OPERATION, 1, 0, 0, 0, 0, control, 0, 0]);
        for (elements, told) in [
            (vec![], 20),
            (vec![ht(0)], 20),
            (vec![ht(1)], 20),
            (vec![ht(5)], 40),
            (vec![ht(7)], 40),
            (vec![ht(5), vht(&[0, 0, 0])], 40),
            (vec![ht(5), vht(&[1, 42, 0])], 80),
            (vec![ht(5), vht(&[1, 42, 50])], 160),
            (vec![ht(5), vht(&[1, 42, 155])], 80),
            (vec![ht(5), vht(&[2, 50, 0])], 160),
            (vec![he(0)], 20),
            (vec![he(2)], 80),
            (vec![he(3)], 160),
            (vec![he_behind_vht(2)], 80),
            (vec![he(3), eht(4)], 320),
            (
                vec![element(EXTENSION, &[EHT_OPERATION, 0, 0, 0, 0, 0])],
                20,
            ),
        ] {
            let bytes = elements.concat();
            assert_eq!(width(&point("x", 1, false, &elements)), told, "{bytes:?}");
        }
        for (elements, told) in [
            (vec![], Generation::Legacy),
            (vec![element(HT_CAPABILITIES, &[0; 26])], Generation::N),
            (
                vec![
                    element(HT_CAPABILITIES, &[0; 26]),
                    element(VHT_CAPABILITIES, &[0; 12]),
                ],
                Generation::Ac,
            ),
            (
                vec![element(EXTENSION, &[HE_CAPABILITIES, 0])],
                Generation::Ax,
            ),
            (
                vec![element(EXTENSION, &[EHT_CAPABILITIES, 0])],
                Generation::Be,
            ),
        ] {
            assert!(generation(&point("x", 1, false, &elements)) == told);
        }
    }

    /// Every beacon cut off at every byte, and every byte of it changed, is read without a fault
    #[test]
    fn beacons_that_do_not_hold_together() {
        let whole = [
            rsn(&[2, 8]),
            wpa(4),
            element(HT_OPERATION, &[36, 5]),
            element(VHT_OPERATION, &[1, 42, 50]),
            element(
                EXTENSION,
                &[HE_OPERATION, 0, 0xc0, 2, 0, 0, 0, 1, 42, 0, 9, 37, 2],
            ),
            element(EXTENSION, &[EHT_OPERATION, 1, 0, 0, 0, 0, 7]),
            element(EXTENSION, &[]),
        ]
        .concat();
        for end in 0..=whole.len() {
            heard(&point("x", 1, true, &[whole[..end].to_vec()])).unwrap();
        }
        for at in 0..whole.len() {
            for value in 0..=255 {
                let mut bytes = whole.clone();
                bytes[at] = value;
                heard(&point("x", 1, true, &[bytes])).unwrap();
            }
        }
        // More suites than there are bytes, and a name longer than a name can be.
        let long = element(RSN, &[1, 0, 0, 0x0f, 0xac, 4, 0xff, 0xff, 0, 0x0f, 0xac, 4]);
        assert!(admitted(true, &[long]).is_none());
        assert!(heard(&point(&"x".repeat(33), 1, false, &[])).is_none());
        let mut nowhere = point("x", 1, false, &[]);
        nowhere.khz = 60_480_000;
        assert!(heard(&nowhere).is_none());
    }

    #[test]
    fn the_band_of_a_channel_by_its_number() {
        let link = Link {
            mode: Mode::Auto,
            profile: "x".into(),
            name: b"x".to_vec(),
            bssid: [2, 0, 0x5e, 0, 0, 1],
            phy: PHY_HE,
            auth: AUTH_WPA3,
            signal: 80,
            receive_kbps: 780_000,
            transmit_kbps: 866_700,
        };
        for (band, numbers) in [
            (Band::Two, &[1, 5, 14][..]),
            (Band::Five, &[36, 64, 100, 144, 149, 165, 177]),
            (Band::Six, &[17, 37, 69, 145, 181, 233]),
        ] {
            for number in numbers {
                let network = unheard(&link, *number).unwrap();
                assert!(network.band == band, "{number}");
                assert_eq!(u32::from(network.channel), *number);
            }
        }
        assert!(unheard(&link, 0).is_none() && unheard(&link, 300).is_none());
    }

    #[test]
    fn signal_of_a_connection_in_percent() {
        assert_eq!([0, 50, 100, 200].map(percent), [-100, -75, -50, -50]);
        assert_eq!([dbm(-52), dbm(40), dbm(i32::MIN)], [-52, 0, -120]);
    }
}
