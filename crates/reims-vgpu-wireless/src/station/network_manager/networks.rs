//! What macOS is told of an access point, from what NetworkManager says of it. NetworkManager
//! passes no beacon on, so what it leaves out is worked out here, or set where nothing tells:
//! - the signal: it gives percent, made from dBm by a formula of its own, which is turned round;
//! - the noise: 0, "not said"; the beacon interval: 100, what access points come set to;
//! - the middle of the width: 5 and 6 GHz have one block of each width a channel can lie in. On
//!   2.4 GHz a 40 MHz network may reach either way, so it is told as 20 MHz wide, which it is too;
//! - 320 MHz is told as the 160 MHz around the primary channel: two blocks of 320 overlap there;
//! - the generation: from the band, the width and the highest rate, which counts 802.11n and ac.
//!   An 802.11ac network 20 or 40 MHz wide whose rate 802.11n reaches too is told as 802.11n;
//! - security: WPA is told as WPA2, whose key is made the same way, and Enhanced Open as open,
//!   which asks for no key either. WEP and enterprise networks have none, since macOS could ask
//!   for no key that opens them: a scan leaves them out, but for the one the host is on, which is
//!   told as WPA2 so that it has its lock.

use super::super::{Band, Generation, Name, Network, Quality, Security};
use super::objects::{ACCESS_POINT, Objects};

/// NM80211Mode: a network with access points, which a station joins.
pub(super) const MODE_STATION: i64 = 2;

/// The band and channel of `frequency` in MHz.
fn channel(frequency: i64) -> Option<(Band, u8)> {
    let (band, channel) = match frequency {
        2412..=2472 => (Band::Two, (frequency - 2407) / 5),
        2484 => (Band::Two, 14),
        5160..=5885 => (Band::Five, (frequency - 5000) / 5),
        5935 => (Band::Six, 2),
        5955..=7115 => (Band::Six, (frequency - 5950) / 5),
        _ => return None,
    };
    Some((band, u8::try_from(channel).ok()?))
}

/// The width a network is told with, of the `width` it has, and the channel in its middle.
fn block(band: Band, channel: u8, width: i64) -> (u16, u8) {
    // The first and last channels of the runs that wider blocks are cut from.
    let runs: &[(u8, u8)] = match band {
        Band::Two => &[],
        Band::Five => &[(36, 64), (100, 144), (149, 177)],
        Band::Six => &[(1, 233)],
    };
    let run = runs
        .iter()
        .find(|run| (run.0..=run.1).contains(&channel) && (channel - run.0).is_multiple_of(4));
    if let Some((first, last)) = run {
        for (told, channels) in [(160, 8), (80, 4), (40, 2)] {
            let lowest = first + (channel - first) / (4 * channels) * (4 * channels);
            let highest = u16::from(lowest) + 4 * (u16::from(channels) - 1);
            if width >= i64::from(told) && highest <= u16::from(*last) {
                return (told, lowest + 2 * (channels - 1));
            }
        }
    }
    (20, channel)
}

/// dBm from percent: NetworkManager makes percent so, -40 dBm and above being 100.
fn signal(percent: i64) -> i16 {
    let lost = 100 - percent.clamp(0, 100) as i16;
    -40 - (lost * 3 + 4) / 5
}

/// How a network admits a station, by its NM80211ApFlags and NM80211ApSecurityFlags; None for
/// one that macOS cannot ask the key of.
fn security(flags: i64, wpa: i64, rsn: i64) -> Option<Security> {
    const PRIVACY: i64 = 0x1;
    const SHARED_KEY: i64 = 0x100;
    const SAE: i64 = 0x400;
    // Enhanced Open, alone or beside an open network of the same name.
    const ENHANCED_OPEN: i64 = 0x800 | 0x1000;
    match ((wpa | rsn) & SHARED_KEY != 0, rsn & SAE != 0) {
        (true, true) => Some(Security::Wpa2Wpa3),
        (true, false) => Some(Security::Wpa2),
        (false, true) => Some(Security::Wpa3),
        (false, false) => {
            let open = flags & PRIVACY == 0 && wpa | rsn == 0;
            (open || rsn & ENHANCED_OPEN != 0).then_some(Security::Open)
        }
    }
}

fn generation(band: Band, width: i64, kbps: i64) -> Generation {
    match band {
        Band::Six => Generation::Ax,
        // 600 Mbit/s is the most 802.11n has.
        Band::Five if width >= 80 || kbps > 600_000 => Generation::Ac,
        _ if kbps > 54_000 => Generation::N,
        _ => Generation::Legacy,
    }
}

/// An address as NetworkManager writes it, `00:11:22:AA:BB:CC`.
fn address(text: &str) -> Option<[u8; 6]> {
    let mut address = [0; 6];
    let mut parts = text.split(':');
    for byte in &mut address {
        *byte = u8::from_str_radix(parts.next()?, 16).ok()?;
    }
    (parts.next().is_none() && address != [0; 6]).then_some(address)
}

/// An access point.
pub(super) struct Heard {
    pub(super) network: Network,
    /// Whether macOS can ask for what opens it.
    pub(super) offered: bool,
    /// The highest rate it says it has, in kbit/s.
    kbps: u32,
}

/// The access point `path`; None for a network without access points, one on a channel no Wi-Fi
/// band here has, or one that is only awaited yet, which has no address.
pub(super) fn heard(objects: &Objects, path: &str) -> Option<Heard> {
    let number = |name| objects.number(path, ACCESS_POINT, name).unwrap_or(0);
    if number("Mode") != MODE_STATION {
        return None;
    }
    let name = objects.get(path, ACCESS_POINT, "Ssid")?.bytes()?;
    let (band, channel) = channel(number("Frequency"))?;
    let (width, center) = block(band, channel, number("Bandwidth"));
    let security = security(number("Flags"), number("WpaFlags"), number("RsnFlags"));
    let kbps = number("MaxBitrate");
    Some(Heard {
        network: Network {
            name: Name::new(name)?,
            bssid: address(objects.get(path, ACCESS_POINT, "HwAddress")?.text()?)?,
            band,
            channel,
            center,
            width,
            signal: signal(number("Strength")),
            noise: 0,
            beacon_interval: 100,
            security: security.unwrap_or(Security::Wpa2),
            generation: generation(band, number("Bandwidth"), kbps),
        },
        offered: security.is_some(),
        kbps: u32::try_from(kbps).unwrap_or(0),
    })
}

/// How the link to `heard` does, at the device's rate `kbps`: NetworkManager gives one rate for
/// both ways and none of what it is made of, so that is the one of the fewest streams which
/// reaches it. A driver that says no rate has the network's own.
pub(super) fn quality(heard: &Heard, kbps: i64) -> Quality {
    let network = &heard.network;
    let kbps = match u32::try_from(kbps) {
        Ok(0) | Err(_) => heard.kbps,
        Ok(kbps) => kbps,
    };
    let (mcs, streams) = coding(network.generation, network.width, kbps);
    Quality {
        transmit_kbps: kbps,
        receive_kbps: kbps,
        signal: network.signal,
        noise: network.noise,
        width: network.width,
        generation: network.generation,
        mcs,
        streams,
        short_guard: network.generation != Generation::Legacy,
    }
}

/// The modulation and coding index and the streams of `kbps`, with the short guard interval.
fn coding(generation: Generation, width: u16, kbps: u32) -> (u8, u8) {
    // Six times the data bits a subcarrier carries in a symbol, by index.
    const BITS: [u32; 10] = [3, 6, 9, 12, 18, 24, 27, 30, 36, 40];
    let indices = match generation {
        Generation::Legacy => return (0, 1),
        Generation::N => 8,
        _ => 10,
    };
    let carriers = match width {
        ..40 => 52,
        40 => 108,
        80 => 234,
        _ => 468,
    };
    for streams in 1..=4 {
        for (mcs, bits) in BITS.iter().take(indices).enumerate() {
            // A symbol takes 3.6 µs. Rates are said rounded, so half a percent less is enough.
            let rate = carriers * bits * u32::from(streams) * 10_000 / 216;
            if rate + rate / 200 >= kbps {
                return (mcs as u8, streams);
            }
        }
    }
    (indices as u8 - 1, 4)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// NetworkManager's own formula, `nm_wifi_utils_level_to_quality` of its source, 1.58.1.
    fn percent(dbm: i32) -> i64 {
        let lost = (dbm.clamp(-100, -40) + 40).abs();
        i64::from(100 - (100.0 * f64::from(lost) / 60.0) as i32)
    }

    #[test]
    fn signal_is_the_dbm_percent_was_made_of() {
        for dbm in -100..=-40 {
            assert_eq!(i32::from(signal(percent(dbm))), dbm);
        }
    }

    #[test]
    fn channels_of_the_three_bands() {
        for (frequency, band, number) in [
            (2412, Band::Two, 1),
            (2472, Band::Two, 13),
            (2484, Band::Two, 14),
            (5180, Band::Five, 36),
            (5885, Band::Five, 177),
            (5955, Band::Six, 1),
            (7115, Band::Six, 233),
        ] {
            assert!(channel(frequency) == Some((band, number)), "{frequency}");
        }
        assert!(channel(0).is_none() && channel(4920).is_none() && channel(60_480).is_none());
    }

    /// The blocks of IEEE Std 802.11-2020, Annex E: 42, 106, 155 and so on are the middles
    #[test]
    fn width_and_its_middle() {
        for (band, primary, width, told) in [
            (Band::Two, 6, 40, (20, 6)),
            (Band::Five, 36, 20, (20, 36)),
            (Band::Five, 40, 40, (40, 38)),
            (Band::Five, 48, 80, (80, 42)),
            (Band::Five, 60, 160, (160, 50)),
            (Band::Five, 104, 80, (80, 106)),
            (Band::Five, 144, 160, (80, 138)),
            (Band::Five, 157, 80, (80, 155)),
            (Band::Five, 165, 0, (20, 165)),
            (Band::Six, 1, 160, (160, 15)),
            (Band::Six, 37, 320, (160, 47)),
            (Band::Six, 233, 80, (20, 233)),
            (Band::Six, 2, 20, (20, 2)),
        ] {
            assert_eq!(block(band, primary, width), told, "channel {primary}");
        }
    }

    #[test]
    fn security_by_its_flags() {
        let of = |flags, wpa, rsn| security(flags, wpa, rsn);
        assert!(of(0, 0, 0) == Some(Security::Open));
        assert!(of(1, 0, 0x188) == Some(Security::Wpa2));
        assert!(of(1, 0x144, 0) == Some(Security::Wpa2), "WPA alone");
        assert!(of(1, 0, 0x488) == Some(Security::Wpa3));
        assert!(of(1, 0, 0x588) == Some(Security::Wpa2Wpa3));
        assert!(of(1, 0, 0x888) == Some(Security::Open), "Enhanced Open");
        assert!(of(0, 0, 0x1000) == Some(Security::Open), "its open twin");
        assert!(of(1, 0, 0).is_none(), "WEP");
        assert!(of(1, 0, 0x288).is_none(), "enterprise");
    }

    #[test]
    fn addresses() {
        assert_eq!(
            address("02:00:5E:10:aB:ff"),
            Some([2, 0, 0x5e, 0x10, 0xab, 0xff])
        );
        for wrong in [
            "",
            "00:00:00:00:00:00",
            "02:00:5E:10:AB",
            "02:00:5E:10:AB:FF:01",
            "x",
        ] {
            assert!(address(wrong).is_none());
        }
    }

    /// 802.11n's 72.2 and 144.4, 802.11ac's 433.3 and 866.7 Mbit/s, and what no rate reaches
    #[test]
    fn coding_of_known_rates() {
        assert_eq!(coding(Generation::N, 20, 72_200), (7, 1));
        assert_eq!(coding(Generation::N, 20, 144_400), (7, 2));
        assert_eq!(coding(Generation::Ac, 80, 433_300), (9, 1));
        assert_eq!(coding(Generation::Ac, 80, 866_700), (9, 2));
        assert_eq!(coding(Generation::Ac, 160, 9_999_999), (9, 4));
        assert_eq!(coding(Generation::Legacy, 20, 54_000), (0, 1));
        assert_eq!(coding(Generation::N, 20, 0), (0, 1));
    }
}
