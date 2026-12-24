//! The records of the reims-wlan device's request and event rings ([`super::wire`]): a request
//! read, with every length and value the guest wrote checked, and an event written.

use std::mem::{offset_of, size_of};

use super::wire::*;
use super::{
    Band, Connection, Generation, Join, JoinFailure, Key, Name, Network, Quality, Secret, Security,
    elements,
};

/// One of the guest's requests.
pub(super) enum Request {
    /// Scan, for one name where it is given.
    Scan { id: u32, name: Option<Name> },
    /// End the scan.
    StopScan,
    /// Join; None for one whose security and key do not go together.
    Join { id: u32, join: Option<Join> },
    /// Leave the network, or with its id give up a join and nothing else.
    Leave { join: u32 },
    /// The guest's Wi-Fi is on, or off; `six` where its kext tells macOS of 6 GHz networks.
    Power { on: bool, six: bool },
    /// The station's address.
    Address,
}

/// Why a join failed, as the wire has it.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Failed {
    /// The radio's reason.
    Radio(JoinFailure),
    /// A newer join, a leave or the host itself took its place.
    Replaced,
}

impl From<JoinFailure> for Failed {
    fn from(reason: JoinFailure) -> Failed {
        Failed::Radio(reason)
    }
}

impl std::fmt::Display for Failed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Failed::Radio(JoinFailure::Other) => "the host gave no reason the guest knows",
            Failed::Radio(JoinFailure::Key) => "the network refused the key",
            Failed::Radio(JoinFailure::NotFound) => "no such network answers",
            Failed::Radio(JoinFailure::Timeout) => "the network did not answer in time",
            Failed::Radio(JoinFailure::Security) => "the host does not offer its security",
            Failed::Replaced => "something newer took its place",
        })
    }
}

/// Why a link went down.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Down {
    /// The guest left.
    Left,
    /// The host's connection ended or moved.
    Host,
    /// The guest turned its Wi-Fi off.
    Power,
}

impl std::fmt::Display for Down {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Down::Left => "the guest left the network",
            Down::Host => "the host's connection ended or moved",
            Down::Power => "the guest turned its Wi-Fi off",
        })
    }
}

/// The `N` bytes at `at` of a record that has them.
fn at<const N: usize>(record: &[u8], at: usize) -> Option<[u8; N]> {
    record.get(at..)?.first_chunk().copied()
}

fn word(record: &[u8], offset: usize) -> Option<u32> {
    at(record, offset).map(u32::from_le_bytes)
}

/// The first `length` of the bytes from `offset` on, where a field of `most` has them.
fn field(record: &[u8], offset: usize, length: usize, most: usize) -> Option<&[u8]> {
    (length <= most).then(|| record.get(offset..offset + length))?
}

/// The request `record` holds; None for a malformed one.
pub(super) fn read(record: &[u8]) -> Option<Request> {
    let kind = word(record, offset_of!(RwlHeader, kind))?;
    let length = word(record, offset_of!(RwlHeader, length))? as usize;
    let id = word(record, offset_of!(RwlHeader, id))?;
    if length < size_of::<RwlHeader>() {
        return None;
    }
    let record = record.get(..length)?;
    match kind {
        RWL_REQUEST_SCAN if id != 0 => {
            let length = word(record, offset_of!(RwlScan, ssid_length))? as usize;
            let name = field(record, offset_of!(RwlScan, ssid), length, RWL_SSID_MAX)?;
            let name = (!name.is_empty()).then(|| Name::new(name)).flatten();
            Some(Request::Scan { id, name })
        }
        RWL_REQUEST_SCAN_STOP => Some(Request::StopScan),
        RWL_REQUEST_JOIN if id != 0 => {
            let [length] = at(record, offset_of!(RwlJoin, ssid_length))?;
            let name = field(
                record,
                offset_of!(RwlJoin, ssid),
                length.into(),
                RWL_SSID_MAX,
            )?;
            let name = Name::new(name).filter(|name| !name.bytes().is_empty())?;
            let bssid = at::<6>(record, offset_of!(RwlJoin, bssid))?;
            let [security] = at(record, offset_of!(RwlJoin, security))?;
            let [kind] = at(record, offset_of!(RwlJoin, key_kind))?;
            let [length] = at(record, offset_of!(RwlJoin, key_length))?;
            let key = field(record, offset_of!(RwlJoin, key), length.into(), RWL_KEY_MAX)?;
            let join = proof(security, kind, key).map(|(security, key)| Join {
                name,
                bssid: (bssid != [0; 6]).then_some(bssid),
                security,
                key,
            });
            Some(Request::Join { id, join })
        }
        RWL_REQUEST_LEAVE => Some(Request::Leave { join: id }),
        RWL_REQUEST_POWER => word(record, offset_of!(RwlPower, on)).map(|bits| Request::Power {
            on: bits & RWL_POWER_ON != 0,
            six: bits & RWL_POWER_SIX != 0,
        }),
        RWL_REQUEST_ADDRESS => {
            at::<6>(record, offset_of!(RwlAddress, address)).map(|_| Request::Address)
        }
        _ => None,
    }
}

/// A join's security and key, where the one takes the other.
fn proof(security: u8, kind: u8, key: &[u8]) -> Option<(Security, Key)> {
    match (security, kind, key.len()) {
        (RWL_SECURITY_OPEN, RWL_KEY_NONE, 0) => Some((Security::Open, Key::None)),
        (RWL_SECURITY_WPA2, RWL_KEY_PMK, 32) => Some((Security::Wpa2, Key::Pmk(Secret::new(key)))),
        (RWL_SECURITY_WPA2, RWL_KEY_PASSWORD, 8..=63) => {
            Some((Security::Wpa2, Key::Password(Secret::new(key))))
        }
        (RWL_SECURITY_WPA3, RWL_KEY_PASSWORD, 1..) => {
            Some((Security::Wpa3, Key::Password(Secret::new(key))))
        }
        _ => None,
    }
}

/// The noise in dBm the guest is told where the host does not say it: a channel of 20 MHz has -101
/// dBm of its own at room temperature, and a receiver adds about 6 dB. macOS takes 0 for a noise
/// of 0 dBm, far above any signal.
const NOISE: i16 = -95;

/// How many dB that noise is under a signal too weak for [`NOISE`]: a radio hears no signal the
/// noise drowns, and the guest's kext gives macOS no noise that the signal is not above.
const HEARD: i16 = 3;

/// The noise to tell beside `signal`, of what the host `said`.
fn noise(said: i16, signal: i16) -> i16 {
    if said == 0 {
        NOISE.min(signal.saturating_sub(HEARD))
    } else {
        said
    }
}

/// An event being written: `size` bytes of zeros behind its header, filled by offset.
struct Event(Vec<u8>);

impl Event {
    fn new(kind: u32, id: u32, size: usize) -> Event {
        let mut event = Event(vec![0; size]);
        event.put(offset_of!(RwlHeader, kind), kind.to_le_bytes());
        event.put(offset_of!(RwlHeader, id), id.to_le_bytes());
        event
    }

    fn put<const N: usize>(&mut self, at: usize, bytes: [u8; N]) {
        self.0[at..at + N].copy_from_slice(&bytes);
    }

    /// The network at `at`, and its elements behind the event's struct.
    fn put_network(&mut self, base: usize, network: &Network) {
        let elements = elements::of(network);
        let name = network.name.bytes();
        self.0[base..base + name.len()].copy_from_slice(name);
        self.put(base + offset_of!(RwlNetwork, bssid), network.bssid);
        self.put(
            base + offset_of!(RwlNetwork, ssid_length),
            // A name is at most 32 bytes.
            [
                name.len() as u8,
                band(network.band),
                network.channel,
                network.center,
            ],
        );
        self.put(
            base + offset_of!(RwlNetwork, width),
            network.width.to_le_bytes(),
        );
        self.put(
            base + offset_of!(RwlNetwork, signal),
            network.signal.to_le_bytes(),
        );
        self.put(
            base + offset_of!(RwlNetwork, noise),
            noise(network.noise, network.signal).to_le_bytes(),
        );
        self.put(
            base + offset_of!(RwlNetwork, beacon_interval),
            network.beacon_interval.to_le_bytes(),
        );
        self.put(
            base + offset_of!(RwlNetwork, capability),
            elements::capability(network).to_le_bytes(),
        );
        self.put(
            base + offset_of!(RwlNetwork, elements_length),
            // elements::of keeps to RWL_ELEMENTS_MAX.
            (elements.len() as u32).to_le_bytes(),
        );
        self.0.extend_from_slice(&elements);
    }

    fn put_quality(&mut self, base: usize, quality: &Quality) {
        let q = quality;
        self.put(
            base + offset_of!(RwlQuality, transmit_kbps),
            q.transmit_kbps.to_le_bytes(),
        );
        self.put(
            base + offset_of!(RwlQuality, receive_kbps),
            q.receive_kbps.to_le_bytes(),
        );
        self.put(
            base + offset_of!(RwlQuality, signal),
            q.signal.to_le_bytes(),
        );
        self.put(
            base + offset_of!(RwlQuality, noise),
            noise(q.noise, q.signal).to_le_bytes(),
        );
        self.put(base + offset_of!(RwlQuality, width), q.width.to_le_bytes());
        self.put(
            base + offset_of!(RwlQuality, phy),
            [phy(q.generation), q.mcs, q.streams, q.short_guard.into()],
        );
    }

    /// The record, its length written.
    fn done(mut self) -> Vec<u8> {
        let length = self.0.len() as u32;
        self.put(offset_of!(RwlHeader, length), length.to_le_bytes());
        self.0
    }
}

fn band(band: Band) -> u8 {
    match band {
        Band::Two => RWL_BAND_2,
        Band::Five => RWL_BAND_5,
        Band::Six => RWL_BAND_6,
    }
}

fn phy(generation: Generation) -> u8 {
    match generation {
        Generation::Legacy => RWL_PHY_LEGACY,
        Generation::N => RWL_PHY_HT,
        Generation::Ac => RWL_PHY_VHT,
        Generation::Ax => RWL_PHY_HE,
        Generation::Be => RWL_PHY_EHT,
    }
}

/// A network the scan `id` found.
pub(super) fn network(id: u32, network: &Network) -> Vec<u8> {
    let mut event = Event::new(RWL_EVENT_NETWORK, id, size_of::<RwlNetworkEvent>());
    event.put_network(offset_of!(RwlNetworkEvent, network), network);
    event.done()
}

/// The end of the scan `id`, with the `count` networks it found where it is `ok`.
pub(super) fn scan_done(id: u32, ok: bool, count: u32) -> Vec<u8> {
    let mut event = Event::new(RWL_EVENT_SCAN_DONE, id, size_of::<RwlScanDone>());
    let status = if ok { RWL_SCAN_OK } else { RWL_SCAN_FAILED };
    event.put(offset_of!(RwlScanDone, status), status.to_le_bytes());
    event.put(offset_of!(RwlScanDone, count), count.to_le_bytes());
    event.done()
}

/// The end of the join `id` without a link.
pub(super) fn join_failed(id: u32, reason: Failed) -> Vec<u8> {
    let mut event = Event::new(RWL_EVENT_JOIN_FAILED, id, size_of::<RwlJoinFailed>());
    let reason = match reason {
        Failed::Radio(JoinFailure::Other) => RWL_JOIN_FAILED_OTHER,
        Failed::Radio(JoinFailure::Key) => RWL_JOIN_FAILED_KEY,
        Failed::Radio(JoinFailure::NotFound) => RWL_JOIN_FAILED_NOT_FOUND,
        Failed::Radio(JoinFailure::Timeout) => RWL_JOIN_FAILED_TIMEOUT,
        Failed::Radio(JoinFailure::Security) => RWL_JOIN_FAILED_SECURITY,
        Failed::Replaced => RWL_JOIN_FAILED_REPLACED,
    };
    event.put(offset_of!(RwlJoinFailed, reason), reason.to_le_bytes());
    event.done()
}

/// The link is up: the answer to the join `id`, or 0 for the host's own connection.
pub(super) fn link_up(id: u32, connection: &Connection) -> Vec<u8> {
    let mut event = Event::new(RWL_EVENT_LINK, id, size_of::<RwlLink>());
    event.put(offset_of!(RwlLink, up), 1u32.to_le_bytes());
    event.put_quality(offset_of!(RwlLink, quality), &connection.quality);
    event.put_network(offset_of!(RwlLink, network), &connection.network);
    event.done()
}

/// The link is down.
pub(super) fn link_down(reason: Down) -> Vec<u8> {
    let mut event = Event::new(RWL_EVENT_LINK, 0, size_of::<RwlLink>());
    let reason = match reason {
        Down::Left => RWL_DOWN_LEFT,
        Down::Host => RWL_DOWN_HOST,
        Down::Power => RWL_DOWN_POWER,
    };
    event.put(offset_of!(RwlLink, reason), reason.to_le_bytes());
    event.done()
}

/// How the link does.
pub(super) fn quality(quality: &Quality) -> Vec<u8> {
    let mut event = Event::new(RWL_EVENT_QUALITY, 0, size_of::<RwlQualityEvent>());
    event.put_quality(offset_of!(RwlQualityEvent, quality), quality);
    event.done()
}

/// [`RWL_EVENT_READY`].
pub(super) fn ready() -> Vec<u8> {
    Event::new(RWL_EVENT_READY, 0, size_of::<RwlHeader>()).done()
}
