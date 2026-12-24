//! The 802.11 information elements of a network, made from what the host's radio says of it
//! (IEEE Std 802.11-2020, 9.4.2). A host's network service names a network's security, band and
//! width but does not pass its beacon on, and macOS reads exactly those out of the beacon: the
//! menu's lock and the way it asks for a password come from the security element, the speed and
//! the "Wi-Fi 5" of its details from the others.
//!
//! A network newer than 802.11ac is given as 802.11ac on 2.4 and 5 GHz: its own elements are left
//! out, as macOS would go by capabilities the host's radio does not report. On 6 GHz there is no
//! 802.11ac, and each network is given as 802.11ax (IEEE Std 802.11ax-2021), with no more than
//! its width takes and two streams.

use super::{Band, Generation, Network, Security};

const NAME: u8 = 0;
const RATES: u8 = 1;
const CHANNEL: u8 = 3;
const TRAFFIC_MAP: u8 = 5;
const HT_CAPABILITIES: u8 = 45;
const SECURITY: u8 = 48;
const MORE_RATES: u8 = 50;
const HT_OPERATION: u8 = 61;
const VHT_CAPABILITIES: u8 = 191;
const VHT_OPERATION: u8 = 192;
const MORE_SECURITY: u8 = 244;
/// The elements whose own number is their body's first byte.
const EXTENDED: u8 = 255;
const HE_CAPABILITIES: u8 = 35;
const HE_OPERATION: u8 = 36;
const HE_6_GHZ_CAPABILITIES: u8 = 59;

/// Each stream of two takes the indices 0 to 9, and no other stream any.
const TWO_STREAMS: [u8; 2] = 0xfffa_u16.to_le_bytes();

/// The traffic map of a network where every beacon tells of waiting traffic, and there is none.
///
/// Only a beacon has this element. macOS 15 looks for it among those of the network it joined: it
/// takes them for a beacon's where it is there, and goes by the name in them. Without it macOS asks
/// again for 5.7 s and saves the network as a hidden one.
const NO_TRAFFIC: [u8; 4] = [0, 1, 0, 0];

/// The beacon's capability field: an access point's, with a key where it has one.
pub(super) fn capability(network: &Network) -> u16 {
    const ACCESS_POINT: u16 = 0x0001;
    const PRIVATE: u16 = 0x0010;
    const SHORT_SLOT: u16 = 0x0400;
    let private = if network.security == Security::Open {
        0
    } else {
        PRIVATE
    };
    ACCESS_POINT | SHORT_SLOT | private
}

/// The network's elements, in the order of their numbers.
pub(super) fn of(network: &Network) -> Vec<u8> {
    let mut out = Vec::with_capacity(192);
    let mut put = |id: u8, body: &[u8]| {
        // Every body here is shorter than 256 bytes.
        out.extend_from_slice(&[id, body.len() as u8]);
        out.extend_from_slice(body);
    };
    put(NAME, network.name.bytes());
    if network.band == Band::Two {
        put(RATES, &[0x82, 0x84, 0x8b, 0x96, 0x0c, 0x12, 0x18, 0x24]);
        put(CHANNEL, &[network.channel]);
    } else {
        put(RATES, &[0x8c, 0x12, 0x98, 0x24, 0xb0, 0x48, 0x60, 0x6c]);
    }
    put(TRAFFIC_MAP, &NO_TRAFFIC);
    let six = network.band == Band::Six;
    if network.generation >= Generation::N && !six {
        put(HT_CAPABILITIES, &ht_capabilities(network.width));
    }
    if let Some(body) = security(network.security) {
        put(SECURITY, &body);
    }
    if network.band == Band::Two {
        put(MORE_RATES, &[0x30, 0x48, 0x60, 0x6c]);
    }
    if network.generation >= Generation::N && !six {
        put(HT_OPERATION, &ht_operation(network));
    }
    if network.generation >= Generation::Ac && network.band == Band::Five {
        put(VHT_CAPABILITIES, &vht_capabilities(network.width));
        put(VHT_OPERATION, &vht_operation(network));
    }
    if six {
        if matches!(network.security, Security::Wpa3 | Security::Wpa2Wpa3) {
            // SAE with a hash to an element, the one way 6 GHz has.
            put(MORE_SECURITY, &[0x20]);
        }
        put(EXTENDED, &he_capabilities(network.width));
        put(EXTENDED, &he_operation(network));
        put(EXTENDED, &he_6_ghz_capabilities());
    }
    out
}

/// The security element: CCMP for all, and the ways to prove the key.
fn security(security: Security) -> Option<Vec<u8>> {
    const SHARED_KEY: u8 = 2;
    const SAE: u8 = 8;
    // Management frames: protected where the station can, and only from one that does.
    const PROTECTS: u16 = 0x0080;
    const DEMANDS: u16 = 0x0040;
    let (ways, frames): (&[u8], u16) = match security {
        Security::Open => return None,
        Security::Wpa2 => (&[SHARED_KEY], 0),
        Security::Wpa3 => (&[SAE], PROTECTS | DEMANDS),
        Security::Wpa2Wpa3 => (&[SHARED_KEY, SAE], PROTECTS),
    };
    const SUITE: [u8; 3] = [0x00, 0x0f, 0xac];
    const CCMP: u8 = 4;
    const BIP: u8 = 6;
    let mut body = vec![1, 0];
    let suite = |body: &mut Vec<u8>, kind: u8| {
        body.extend_from_slice(&SUITE);
        body.push(kind);
    };
    suite(&mut body, CCMP);
    body.extend_from_slice(&[1, 0]);
    suite(&mut body, CCMP);
    body.extend_from_slice(&[ways.len() as u8, 0]);
    for way in ways {
        suite(&mut body, *way);
    }
    body.extend_from_slice(&frames.to_le_bytes());
    if frames != 0 {
        body.extend_from_slice(&[0, 0]); // no key named
        suite(&mut body, BIP);
    }
    Some(body)
}

fn ht_capabilities(width: u16) -> [u8; 26] {
    const WIDE: u16 = 0x0002;
    const NO_POWER_SAVE: u16 = 0x000c;
    const SHORT_GUARDS: u16 = 0x0060;
    let mut body = [0; 26];
    let wide = if width >= 40 { WIDE } else { 0 };
    body[..2].copy_from_slice(&(wide | NO_POWER_SAVE | SHORT_GUARDS).to_le_bytes());
    body[2] = 0x17; // aggregates of 64 KiB, 4 µs apart
    body[3..5].copy_from_slice(&[0xff, 0xff]); // the indices of two streams
    body
}

fn ht_operation(network: &Network) -> [u8; 22] {
    let mut body = [0; 22];
    body[0] = network.channel;
    if network.width >= 40 {
        // The other half lies above, or below, and stations may use both. The channels of a
        // wider network pair up the same way, from its lowest on.
        const ABOVE: u8 = 1;
        const BELOW: u8 = 3;
        const BOTH: u8 = 4;
        let above = if network.width == 40 {
            network.center > network.channel
        } else {
            primary_place(network) % 2 == 0
        };
        body[1] = BOTH | if above { ABOVE } else { BELOW };
    }
    body
}

/// Where the primary channel lies among the 20 MHz channels of the whole width, from the lowest.
fn primary_place(network: &Network) -> u8 {
    let half = (network.width / 20).saturating_sub(1).saturating_mul(2);
    let lowest = u16::from(network.center).saturating_sub(half);
    (u16::from(network.channel).saturating_sub(lowest) / 4) as u8
}

fn vht_capabilities(width: u16) -> [u8; 12] {
    const SHORT_GUARD_80: u32 = 0x20;
    const WIDTH_160: u32 = 0x04;
    const SHORT_GUARD_160: u32 = 0x40;
    let wide = if width >= 160 {
        WIDTH_160 | SHORT_GUARD_160
    } else {
        0
    };
    let mut body = [0; 12];
    body[..4].copy_from_slice(&(SHORT_GUARD_80 | wide).to_le_bytes());
    body[4..6].copy_from_slice(&TWO_STREAMS); // received
    body[8..10].copy_from_slice(&TWO_STREAMS); // sent
    body
}

fn vht_operation(network: &Network) -> [u8; 5] {
    let (wide, [first, second]) = match network.width {
        ..80 => (0, [0, 0]),
        80 => (1, [network.center, 0]),
        _ => (1, middles_of_160(network)),
    };
    [wide, first, second, TWO_STREAMS[0], TWO_STREAMS[1]]
}

/// The middle of the 80 MHz with the primary channel, then the middle of it all.
fn middles_of_160(network: &Network) -> [u8; 2] {
    let middle = network.center;
    let first = if primary_place(network) < 4 {
        middle.saturating_sub(8)
    } else {
        middle.saturating_add(8)
    };
    [first, middle]
}

fn he_capabilities(width: u16) -> Vec<u8> {
    const CONTROL: u8 = 0x01;
    const WIDTHS_40_80: u8 = 0x04;
    const WIDTH_160: u8 = 0x08;
    const LDPC: u8 = 0x20;
    /// Each stream of two takes the indices 0 to 11, and no other stream any.
    const TWO_STREAMS: [u8; 2] = 0xfffa_u16.to_le_bytes();
    let mut body = vec![0; 18];
    body[0] = HE_CAPABILITIES;
    body[1] = CONTROL; // the first of 6 bytes of the access layer's
    body[7] = match width {
        ..40 => 0,
        40..160 => WIDTHS_40_80,
        160.. => WIDTHS_40_80 | WIDTH_160,
    }; // the first of 11 bytes of the radio's
    body[8] = LDPC;
    // Received and sent, up to 80 MHz, and once more at 160.
    for _ in 0..if width >= 160 { 4 } else { 2 } {
        body.extend_from_slice(&TWO_STREAMS);
    }
    body
}

fn he_operation(network: &Network) -> [u8; 12] {
    const NO_SEND_THRESHOLD: u32 = 0x3ff << 4;
    const NO_LONG_RANGE: u32 = 0x01_0000;
    const SAYS_6_GHZ: u32 = 0x02_0000;
    const NO_COLOR: u8 = 0x80;
    /// One stream takes the indices 0 to 7.
    const ONE_STREAM: [u8; 2] = 0xfffc_u16.to_le_bytes();
    let [a, b, c, _] = (NO_SEND_THRESHOLD | NO_LONG_RANGE | SAYS_6_GHZ).to_le_bytes();
    let (wide, [first, second]) = match network.width {
        ..40 => (0, [network.channel, 0]),
        40..80 => (1, [network.center, 0]),
        80..160 => (2, [network.center, 0]),
        160.. => (3, middles_of_160(network)),
    };
    let slowest = 6; // Mbit/s
    [
        HE_OPERATION,
        a,
        b,
        c,
        NO_COLOR,
        ONE_STREAM[0],
        ONE_STREAM[1],
        network.channel,
        wide,
        first,
        second,
        slowest,
    ]
}

fn he_6_ghz_capabilities() -> [u8; 3] {
    const APART_4_US: u16 = 5;
    const AGGREGATES_1_MIB: u16 = 7 << 3;
    const NO_POWER_SAVE: u16 = 3 << 9;
    let [low, high] = (APART_4_US | AGGREGATES_1_MIB | NO_POWER_SAVE).to_le_bytes();
    [HE_6_GHZ_CAPABILITIES, low, high]
}
