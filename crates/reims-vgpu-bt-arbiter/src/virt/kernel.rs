//! What the virtual controller answers a kernel's own stack beyond what the arbiter asks of it
//! (its [`Caps::kernel`](super::Caps::kernel)): the commands the Linux stack's init, power-on and
//! link setup send to a dual-mode LE controller, each answered as a controller with the
//! virtual one's capabilities would, its return parameters as long as the kernel's own structs
//! for them (include/net/bluetooth/hci.h, `hci_rp_*`), so the kernel takes each answer.
//!
//! An opcode not here, nor among the virtual controller's own answers, is answered Unknown HCI
//! Command and recorded ([`Virt::unknown`](super::Virt::unknown)): a tier-2 run lists them, and
//! each one that stops the kernel is answered here next.

use std::collections::BTreeMap;

use reims_vgpu_wireless::bluetooth::h4;

use super::{Caps, Link};
use crate::hci;

/// The name the controller answers Read Local Name with, before any write of the host's.
pub const NAME: &[u8] = b"reims-vgpu tier-2 radio";

/// The longest local name (`HCI_MAX_NAME_LENGTH`): Read Local Name's whole field.
const NAME_FIELD: usize = 248;

/// What a classic peer says it can do, by page: its LMP features, those of a headset of today
/// with no LE; its host's, simple pairing and secure connections; and secure connections again,
/// its controller's.
const REMOTE_FEATURES: [[u8; 8]; 3] = [
    [0xbf, 0xfe, 0x8f, 0xfe, 0x9b, 0xff, 0x59, 0x87],
    [0x09, 0, 0, 0, 0, 0, 0, 0],
    [0, 0x01, 0, 0, 0, 0, 0, 0],
];

/// How the controller answers a command the kernel sent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Answer {
    /// A Command Complete with these return parameters, the status first.
    Complete(Vec<u8>),
    /// A Command Status with this status, and, where it is success, this event after it (its H4
    /// bytes).
    Status(u8, Option<Vec<u8>>),
}

/// The answer to `opcode` with `params`, where it is one of the kernel's commands answered here:
/// `caps` are the controller's, `links` its connections.
pub fn answer(
    caps: &Caps,
    links: &BTreeMap<u16, Link>,
    opcode: u16,
    params: &[u8],
) -> Option<Answer> {
    let handle = hci::handle_at(params, 0);
    let [lo, hi] = handle.to_le_bytes();
    let linked = links.contains_key(&handle);
    let complete = |r: &[u8]| Some(Answer::Complete(r.to_vec()));
    // A Command Complete naming the link, with `more` after its handle.
    let of_link = |more: &[u8]| {
        let status = if linked { 0 } else { hci::UNKNOWN_CONNECTION };
        complete(&[&[status, lo, hi][..], more].concat())
    };
    match opcode {
        // Writes of BR/EDR settings the host owns, which a controller takes and keeps no answer
        // for: Set Event Filter, Write Local Name, Write Connection Accept Timeout, Write Page
        // Timeout, Write Scan Enable, Write Page Scan Activity, Write Inquiry Scan Activity,
        // Write Authentication Enable, Write Class of Device, Write Voice Setting, Write Current
        // IAC LAP, Write Inquiry Scan Type, Write Inquiry Mode, Write Page Scan Type, Write
        // Extended Inquiry Response, Set Controller To Host Flow Control, Host Buffer Size, Write
        // Default Link Policy Settings, Write Synchronous Flow Control Enable (which the kernel
        // sends a controller on /dev/vhci, whose driver sets HCI_QUIRK_SYNC_FLOWCTL_SUPPORTED);
        // and LE Set Host Feature.
        0x0c05 | 0x0c13 | 0x0c16 | 0x0c18 | 0x0c1a | 0x0c1c | 0x0c1e | 0x0c20 | 0x0c24 | 0x0c26
        | 0x0c3a | 0x0c43 | 0x0c45 | 0x0c47 | 0x0c52 | 0x0c31 | 0x0c33 | 0x0c2f | 0x080f
        | 0x2074 => complete(&[0]),
        // Inquiry Cancel and Exit Periodic Inquiry Mode, which the arbiter sends R at the host's
        // Reset to end an inquiry, its answers going to neither stack (arbiter/reset.rs): the
        // radio never inquires, so it refuses both with Command Disallowed.
        0x0402 | 0x0404 => complete(&[hci::COMMAND_DISALLOWED]),
        // Read Local Name.
        0x0c14 => {
            let mut r = vec![0];
            r.extend_from_slice(NAME);
            r.resize(NAME_FIELD.saturating_add(1), 0);
            complete(&r)
        }
        // Read Page Timeout: 0x2000 slots, the specification's default.
        0x0c17 => complete(&[0, 0x00, 0x20]),
        // Read Scan Enable: none.
        0x0c19 => complete(&[0, 0]),
        // Read Page Scan Activity: the default interval 0x0800 and window 0x0012, the values the
        // kernel writes when it is not fast connectable, so it writes nothing.
        0x0c1b => complete(&[0, 0x00, 0x08, 0x12, 0x00]),
        // Read Class of Device: none.
        0x0c23 => complete(&[0, 0, 0, 0]),
        // Read Number of Supported IAC: one, the general inquiry access code.
        0x0c38 => complete(&[0, 1]),
        // Read Current IAC LAP: the general inquiry access code, 0x9e8b33.
        0x0c39 => complete(&[0, 1, 0x33, 0x8b, 0x9e]),
        // Read Inquiry Response Transmit Power Level: 0 dBm.
        0x0c58 => complete(&[0, 0]),
        // Read LE Host Support: LE on, simultaneous LE and BR/EDR off.
        0x0c6c => complete(&[0, 1, 0]),
        // Read Stored Link Key: none stored, room for none.
        0x0c0d => complete(&[0, 0, 0, 0, 0]),
        // Delete Stored Link Key: none deleted.
        0x0c12 => complete(&[0, 0, 0]),
        // Read Synchronization Train Parameters: interval 0x0080, timeout 0x0002ee00, no
        // service data.
        0x0c77 => complete(&[0, 0x80, 0x00, 0x00, 0xee, 0x02, 0x00, 0]),
        // Read Default Link Policy Settings: none.
        0x080e => complete(&[0, 0, 0]),
        // Read Local Supported Codecs, v1 and v2: no standard codec and no vendor one.
        0x100b | 0x100d => complete(&[0, 0, 0]),
        // Read Local Simple Pairing Options: none, the largest key 16 octets.
        0x100c => complete(&[0, 0, 16]),
        // Get MWS Transport Layer Configuration: no transport.
        0x140c => complete(&[0, 0]),
        // LE Read Advertising Physical Channel Tx Power: 0 dBm.
        0x2007 => complete(&[0, 0]),
        // LE Read Supported States: every state and combination of the first 42 bits.
        0x201c => complete(&[0, 0xff, 0xff, 0xff, 0xff, 0xff, 0x03, 0, 0]),
        // LE Read Suggested Default Data Length: 27 octets in 328 us, the specification's
        // initial values.
        0x2023 => complete(&[0, 0x1b, 0x00, 0x48, 0x01]),
        // LE Read Buffer Size v2: the LE buffers of v1, and no ISO buffers.
        0x2060 => {
            let (len, n) = caps.le_buffers;
            let mut r = vec![0];
            r.extend_from_slice(&len.to_le_bytes());
            r.extend_from_slice(&[n, 0, 0, 0]);
            complete(&r)
        }
        // LE Remote Connection Parameter Request Reply and LE Set Data Length: the link's handle.
        0x2020 | 0x2022 => {
            let status = if linked { 0 } else { hci::UNKNOWN_CONNECTION };
            complete(&[status, lo, hi])
        }
        // LE Read PHY: 1M both ways.
        0x2030 => {
            let status = if linked { 0 } else { hci::UNKNOWN_CONNECTION };
            complete(&[status, lo, hi, 1, 1])
        }
        // LE Read Remote Features: LE Encryption, Data Length Extension and LL Privacy, as the
        // controller's own.
        0x2016 => Some(on_link(linked, || {
            h4::event(hci::LE_META, &[0x04, 0, lo, hi, 0x61, 0, 0, 0, 0, 0, 0, 0])
        })),
        // Read Remote Version Information: Bluetooth 5.3, the controller's own company.
        0x041d => Some(on_link(linked, || {
            let [_, _, _, _, c0, c1, s0, s1] = caps.version;
            h4::event(
                hci::READ_REMOTE_VERSION_COMPLETE,
                &[0, lo, hi, 0x0c, c0, c1, s0, s1],
            )
        })),
        // Change Connection Packet Type: the types asked for.
        0x040f => Some(on_link(linked, || {
            let (low, high) = (hci::u8_at(params, 2), hci::u8_at(params, 3));
            h4::event(hci::PACKET_TYPE_CHANGED, &[0, lo, hi, low, high])
        })),
        // Read Remote Supported Features.
        0x041b => Some(on_link(linked, || {
            let mut e = vec![0, lo, hi];
            e.extend(REMOTE_FEATURES.iter().flatten().take(8));
            h4::event(hci::READ_REMOTE_FEATURES_COMPLETE, &e)
        })),
        // Read Remote Extended Features: pages 0 to 2.
        0x041c => Some(on_link(linked, || {
            let page = hci::u8_at(params, 2);
            let features = REMOTE_FEATURES.get(usize::from(page));
            let status = if features.is_some() {
                0
            } else {
                hci::INVALID_PARAMETERS
            };
            let mut e = vec![status, lo, hi, page, 2];
            e.extend_from_slice(features.unwrap_or(&[0; 8]));
            h4::event(hci::REMOTE_EXTENDED_FEATURES_COMPLETE, &e)
        })),
        // Read Clock Offset.
        0x041f => Some(on_link(linked, || {
            h4::event(hci::CLOCK_OFFSET_COMPLETE, &[0, lo, hi, 0x34, 0x12])
        })),
        // QoS Setup and Flow Specification: what was asked for.
        0x0807 | 0x0810 => Some(on_link(linked, || {
            let (code, len) = if opcode == 0x0807 {
                (hci::QOS_SETUP_COMPLETE, 21)
            } else {
                (hci::FLOW_SPECIFICATION_COMPLETE, 22)
            };
            let mut e = vec![0];
            e.extend_from_slice(params);
            e.resize(len, 0);
            h4::event(code, &e)
        })),
        // Refresh Encryption Key.
        0x0c53 => Some(on_link(linked, || {
            h4::event(hci::ENCRYPTION_KEY_REFRESH_COMPLETE, &[0, lo, hi])
        })),
        // Enhanced Flush: nothing was held.
        0x0c5f => Some(on_link(linked, || {
            h4::event(hci::ENHANCED_FLUSH_COMPLETE, &[lo, hi])
        })),
        // Sniff Subrating, Flush, Write Automatic Flush Timeout, Write Link Supervision Timeout,
        // Reset Failed Contact Counter.
        0x0811 | 0x0c08 | 0x0c28 | 0x0c37 | 0x1402 => of_link(&[]),
        // Read Automatic Flush Timeout: none.
        0x0c27 => of_link(&[0, 0]),
        // Read Link Supervision Timeout: 20 s.
        0x0c36 => of_link(&[0x00, 0x7d]),
        // Read Transmit Power Level: 4 dBm.
        0x0c2d => of_link(&[4]),
        // Read Failed Contact Counter: none.
        0x1401 => of_link(&[0, 0]),
        // Read Link Quality: the best.
        0x1403 => of_link(&[0xff]),
        // Read AFH Channel Map: hopping over all 79 channels.
        0x1406 => of_link(&[
            1, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7f,
        ]),
        // Read Clock: at 0, its accuracy unknown.
        0x1407 => of_link(&[0, 0, 0, 0, 0xff, 0xff]),
        // Read Encryption Key Size: 16 octets.
        0x1408 => of_link(&[16]),
        // LE Connection Update: the link keeps a 30 ms interval, no latency, a 720 ms timeout.
        0x2013 => Some(on_link(linked, || {
            h4::event(
                hci::LE_META,
                &[0x03, 0, lo, hi, 0x18, 0x00, 0x00, 0x00, 0x48, 0x00],
            )
        })),
        // LE Set PHY: the link stays on 1M both ways.
        0x2032 => Some(on_link(linked, || {
            h4::event(hci::LE_META, &[0x0c, 0, lo, hi, 1, 1])
        })),
        _ => None,
    }
}

/// A Command Status for a command on a link: success and `event` after it where the handle has
/// a link, else Unknown Connection Identifier.
fn on_link(linked: bool, event: impl FnOnce() -> Vec<u8>) -> Answer {
    if linked {
        Answer::Status(0, Some(event()))
    } else {
        Answer::Status(hci::UNKNOWN_CONNECTION, None)
    }
}
