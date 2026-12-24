//! The radio's air in tier 2, and the payloads its items count: the controller's capabilities,
//! the virtual peers, and the ATT frames each peer sends or takes, numbered so that one packet
//! is found again on R and on H.
//!
//! Every address here is made up for the run; none is a device's, and none is printed.

use super::mouse;
use crate::virt::bredr::Classic;
use crate::virt::{Caps, Peer};

/// R's public address: the radio's, which H also takes through the arbiter.
pub const R_PUBLIC: [u8; 6] = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66];

/// The keyboard the host reconnects and hears reports from: public, connectable.
pub const KEYBOARD: [u8; 6] = [0x01, 0x00, 0x00, 0x00, 0x4b, 0x00];

/// The audio sink the host streams to: public, connectable.
pub const SINK: [u8; 6] = [0x02, 0x00, 0x00, 0x00, 0x4b, 0x00];

/// The peer the guest links to and floods: public, connectable.
pub const GUEST_PEER: [u8; 6] = [0x03, 0x00, 0x00, 0x00, 0x4b, 0x00];

/// A peer on no air: the guest's create to it never completes.
pub const ABSENT: [u8; 6] = [0x04, 0x00, 0x00, 0x00, 0x4b, 0x00];

/// The guest's LE identity, which its hello names: a static random address.
pub const IDENTITY: [u8; 6] = [0x05, 0x00, 0x00, 0x00, 0x4b, 0xc6];

/// The ATT fixed channel (L2CAP CID 0x0004), which every frame here is on.
pub const ATT_CID: u16 = 0x0004;

/// ATT's Handle Value Notification: a keyboard's report.
pub const NOTIFY: u8 = 0x1b;

/// ATT's Write Command: the host's audio and the guest's flood.
pub const WRITE: u8 = 0x52;

/// The keyboard's report attribute.
pub const REPORT_HANDLE: u16 = 0x0010;

/// The sink's audio attribute.
pub const AUDIO_HANDLE: u16 = 0x0020;

/// The guest peer's attribute the guest floods.
pub const FLOOD_HANDLE: u16 = 0x0030;

/// The bytes of a keyboard report's value: its number and padding, as long as a boot keyboard
/// report.
pub const REPORT_VALUE: usize = 8;

/// The bytes of one audio write's ATT PDU: an A2DP-like packet every 5 ms.
pub const AUDIO_PDU: usize = 200;

/// The radio's capabilities: the virtual controller's own, as a whole controller under the
/// kernel's stack, dual-mode, its LE buffers shared with BR/EDR's eight (LE Read Buffer Size's
/// number 0), so the arbiter splits that one pool between the host and the guest.
pub fn caps() -> Caps {
    Caps {
        public: R_PUBLIC,
        le_buffers: (251, 0),
        acl_buffers: (1021, 8),
        kernel: true,
        ..Caps::default()
    }
}

/// The radio as a virtual machine's: as [`caps`], with eight buffers of LE's own, as today's
/// adapters have them.
pub fn machine_caps() -> Caps {
    Caps {
        le_buffers: (251, 8),
        ..caps()
    }
}

/// The peers on the radio's air at the start: the keyboard, the sink and the guest's peer, each
/// advertising connectably under its public address.
pub fn peers() -> Vec<Peer> {
    [KEYBOARD, SINK, GUEST_PEER]
        .into_iter()
        .map(|a| Peer::connectable(0, a))
        .collect()
}

/// The name of [`named`]'s LE keyboard.
pub const KEYBOARD_NAME: &[u8] = b"Scripted keyboard";

/// The name of [`named`]'s classic headset.
pub const HEADSET_NAME: &[u8] = b"Scripted headset";

/// The address of [`named`]'s LE mouse, a static random one.
pub const MOUSE: [u8; 6] = [0x21, 0x22, 0x23, 0x24, 0x25, 0xc6];

/// What a virtual machine's scan finds on the air: an LE keyboard that advertises what one
/// waiting to be paired does (general discoverable, its appearance, the HID service and its
/// name) and does no more, the LE mouse, which pairs and moves ([`mouse`]), and a classic headset
/// in its pairing mode, which answers inquiries with its name, pairs, and has a stream opened to
/// it ([`super::headset`]).
pub fn named() -> (Vec<Peer>, Vec<Classic>) {
    let mut keyboard = Peer::connectable(0, KEYBOARD);
    keyboard.data = vec![2, 0x01, 0x06, 3, 0x19, 0xc1, 0x03, 3, 0x03, 0x12, 0x18];
    keyboard
        .data
        .push(u8::try_from(KEYBOARD_NAME.len().saturating_add(1)).unwrap_or(u8::MAX));
    keyboard.data.push(0x09);
    keyboard.data.extend_from_slice(KEYBOARD_NAME);
    let mut moving = Peer::connectable(1, MOUSE);
    let data = mouse::advertising();
    let len = data.first().copied().unwrap_or(0);
    moving.data = data.into_iter().skip(1).take(usize::from(len)).collect();
    moving.keyed = true;
    let mut headset = Classic::sink(SINK);
    headset.name = HEADSET_NAME.to_vec();
    headset.pairing_mode();
    (vec![keyboard, moving], vec![headset])
}

/// An ATT PDU: `opcode`, `handle`, then the number `seq` and zeros to `len` bytes in all.
pub fn pdu(opcode: u8, handle: u16, seq: u32, len: usize) -> Vec<u8> {
    let mut p = Vec::with_capacity(len.max(7));
    p.push(opcode);
    p.extend_from_slice(&handle.to_le_bytes());
    p.extend_from_slice(&seq.to_le_bytes());
    p.resize(len.max(7), 0);
    p
}

/// An L2CAP basic frame on the ATT channel carrying `pdu`.
pub fn frame(pdu: &[u8]) -> Vec<u8> {
    let len = u16::try_from(pdu.len()).unwrap_or(u16::MAX);
    let mut f = Vec::with_capacity(pdu.len().saturating_add(4));
    f.extend_from_slice(&len.to_le_bytes());
    f.extend_from_slice(&ATT_CID.to_le_bytes());
    f.extend_from_slice(pdu);
    f
}

/// The keyboard's report numbered `seq`, as the L2CAP frame its link carries.
pub fn report(seq: u32) -> Vec<u8> {
    frame(&pdu(
        NOTIFY,
        REPORT_HANDLE,
        seq,
        REPORT_VALUE.saturating_add(3),
    ))
}

/// The number an L2CAP frame on the ATT channel carries, where its PDU is `opcode` on
/// `handle`.
pub fn numbered(frame: &[u8], opcode: u8, handle: u16) -> Option<u32> {
    let cid = u16::from_le_bytes([*frame.get(2)?, *frame.get(3)?]);
    let op = *frame.get(4)?;
    let h = u16::from_le_bytes([*frame.get(5)?, *frame.get(6)?]);
    if cid != ATT_CID || op != opcode || h != handle {
        return None;
    }
    Some(u32::from_le_bytes([
        *frame.get(7)?,
        *frame.get(8)?,
        *frame.get(9)?,
        *frame.get(10)?,
    ]))
}
