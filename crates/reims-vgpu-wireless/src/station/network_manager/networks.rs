//! What macOS is told of an access point, from what NetworkManager says of it. NetworkManager
//! passes no beacon on, so what it leaves out is worked out here, or set where nothing tells:
//! - the signal: it gives percent, made from dBm by formulas of its own, which are turned round
//!   ([`strength`]);
//! - the noise: 0, "not said", for which the guest is told a usual one; the beacon interval: 100,
//!   what access points come set to;
//! - the middle of the width: 5 and 6 GHz have one block of each width a channel can lie in. On
//!   2.4 GHz a 40 MHz network may reach either way, so it is told as 20 MHz wide, which it is too;
//! - 320 MHz is told as the 160 MHz around the primary channel: two blocks of 320 overlap there;
//! - the generation: from the band, the width and the highest rate, which counts 802.11n and ac.
//!   An 802.11ac network 20 or 40 MHz wide whose rate 802.11n reaches too is told as 802.11n;
//! - security: WPA is told as WPA2, whose key is made the same way, and Enhanced Open as open,
//!   which asks for no key either. WEP and enterprise networks have none, since macOS could ask
//!   for no key that opens them: a scan leaves them out, but for the one the host is on, which is
//!   told as WPA2 so that it has its lock.
//!
//! Where NetworkManager's Wi-Fi runs on iwd, it knows less: each network is one access point, whose
//! address, channel and rate it makes up but for the one the host is on, and of a network with a
//! key it doesn't say which of WPA2 and WPA3 it takes. Such a one is told as both: a guest that has
//! WPA3 then gives the password itself, which iwd takes for either ([`Heard::of_iwd`]).

use super::super::host::{block, channel, coding};
use super::super::{Band, Generation, Name, Network, Quality, Security};
use super::objects::{ACCESS_POINT, Objects};
use super::strength;

/// NM80211Mode: a network with access points, which a station joins.
pub(super) const MODE_STATION: i64 = 2;

/// NM80211ApFlags' word that a network encrypts, and NM80211ApSecurityFlags' for a shared key.
const PRIVACY: i64 = 0x1;
const SHARED_KEY: i64 = 0x100;

/// Whether NetworkManager has a network with these flags from iwd: a beacon that names a shared key
/// says that it encrypts too, and what NetworkManager makes of iwd's networks does not.
fn of_iwd(flags: i64, wpa: i64, rsn: i64) -> bool {
    flags & PRIVACY == 0 && wpa == 0 && rsn & SHARED_KEY != 0
}

/// How a network admits a station, by its NM80211ApFlags and NM80211ApSecurityFlags; None for
/// one that macOS cannot ask the key of.
fn security(flags: i64, wpa: i64, rsn: i64) -> Option<Security> {
    const SAE: i64 = 0x400;
    // Enhanced Open, alone or beside an open network of the same name.
    const ENHANCED_OPEN: i64 = 0x800 | 0x1000;
    if of_iwd(flags, wpa, rsn) {
        return Some(Security::Wpa2Wpa3);
    }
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
    /// Whether NetworkManager has it from iwd ([`of_iwd`]).
    pub(super) of_iwd: bool,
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
    let (flags, wpa, rsn) = (number("Flags"), number("WpaFlags"), number("RsnFlags"));
    let security = security(flags, wpa, rsn);
    let kbps = number("MaxBitrate");
    Some(Heard {
        network: Network {
            name: Name::new(name)?,
            bssid: address(objects.get(path, ACCESS_POINT, "HwAddress")?.text()?)?,
            band,
            channel,
            center,
            width,
            signal: strength::heard(number("Strength")),
            noise: 0,
            beacon_interval: 100,
            security: security.unwrap_or(Security::Wpa2),
            generation: generation(band, number("Bandwidth"), kbps),
        },
        offered: security.is_some(),
        of_iwd: of_iwd(flags, wpa, rsn),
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

#[cfg(test)]
mod tests {
    use super::*;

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
        assert!(of(0, 0, 0x188) == Some(Security::Wpa2Wpa3), "iwd's");
        assert!(of(0, 0, 0x288).is_none(), "iwd's enterprise");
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
}
