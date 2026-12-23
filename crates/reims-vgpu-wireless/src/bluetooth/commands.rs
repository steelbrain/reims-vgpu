//! The commands the controller answers, and how. Every command but Inquiry gets a Command
//! Complete event (volume 4, part E, 7.7.14): its opcode, then its return parameters, a status
//! byte first.
//!
//! - Inquiry gets Command Status (7.7.15), and an accepted one ends with Inquiry Complete once
//!   its length has passed, with no device found, as an adapter's does with nothing near it.
//!   Refused, it would come again at once for as long as the guest looks for devices: macOS
//!   26.7.2 repeated a refused one 22,863 times in half a minute, and its Bluetooth daemon,
//!   turned off meanwhile, did not stop but started anew 10 s later (measured). Inquiry Cancel
//!   ends one early, with no Inquiry Complete, and is disallowed where none runs.
//! - A standard command in [`KNOWN`] gets a status of success and return parameters of the
//!   length the specification gives it: the controller's identity and fixed values for the reads,
//!   what the host last wrote for the reads of a setting it writes, zeros for the rest. Set
//!   Controller To Host Flow Control takes only off (0), the value that asks nothing of the
//!   model, and refuses another (`zero_only`); Write Default Erroneous Data Reporting takes
//!   either defined value, which Read Default Erroneous Data Reporting answers. Each known
//!   command's bit, where the specification's table has one (Read Local Supported Commands has
//!   none), is set in the map Read Local Supported Commands answers, and no other bit is.
//! - Any other standard command gets the status Unknown HCI Command (0x01) and nothing else.
//! - A vendor command (group 0x3f) gets the same: the controller has no vendor's commands, as an
//!   adapter the guest's stack takes for a third party's.

use super::identity;

/// The status of success.
pub const SUCCESS: u8 = 0x00;

/// The status of a command the controller does not know.
pub const UNKNOWN_COMMAND: u8 = 0x01;

/// The status Command Disallowed.
pub const DISALLOWED: u8 = 0x0c;

/// The status Unsupported Feature or Parameter Value.
pub const UNSUPPORTED_VALUE: u8 = 0x11;

/// The status Invalid HCI Command Parameters.
pub const INVALID_PARAMETERS: u8 = 0x12;

/// The code of the Inquiry Complete event.
pub const INQUIRY_COMPLETE: u8 = 0x01;

/// The code of the Command Complete event.
pub const COMMAND_COMPLETE: u8 = 0x0e;

/// The code of the Command Status event.
pub const COMMAND_STATUS: u8 = 0x0f;

/// Hardware Error: the controller failed, and its stack is to reset it (volume 4, part E,
/// 7.7.16).
pub const HARDWARE_ERROR: u8 = 0x10;

/// Inquiry.
pub const INQUIRY: u16 = 0x0401;

/// Inquiry Cancel.
pub const INQUIRY_CANCEL: u16 = 0x0402;

/// HCI Reset.
pub const RESET: u16 = 0x0c03;

/// Read BD_ADDR.
pub const READ_BD_ADDR: u16 = 0x1009;

/// A standard command the model answers: its opcode, its bit in the map of supported commands
/// (octet × 8 + bit), and the length of its return parameters, the status byte included.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Known {
    /// The opcode.
    pub opcode: u16,
    /// Its bit in the supported commands' map, or None for a command the map has no bit for.
    pub bit: Option<u16>,
    /// The length of its return parameters, status included; for Inquiry, which has none, its
    /// status alone.
    pub returns: usize,
}

/// One entry of [`KNOWN`], with its bit.
const fn known(opcode: u16, bit: u16, returns: usize) -> Known {
    Known {
        opcode,
        bit: Some(bit),
        returns,
    }
}

/// One entry of [`KNOWN`] that the map of supported commands has no bit for, or that the model
/// answers and does not name: macOS asks for the data length's commands whatever is named, and the
/// model has no such feature ([`identity::LE_FEATURES`]).
const fn unlisted(opcode: u16, returns: usize) -> Known {
    Known {
        opcode,
        bit: None,
        returns,
    }
}

/// The standard commands the model answers, by opcode: their bits and the lengths of their
/// return parameters are the Core specification's (volume 4, part E, 6.27 and 7).
pub const KNOWN: &[Known] = &[
    known(0x0401, 0, 1),     // Inquiry
    known(0x0402, 1, 1),     // Inquiry Cancel
    known(0x080e, 43, 3),    // Read Default Link Policy Settings
    known(0x080f, 44, 1),    // Write Default Link Policy Settings
    known(0x0c01, 46, 1),    // Set Event Mask
    known(RESET, 47, 1),     // Reset
    known(0x0c05, 48, 1),    // Set Event Filter
    known(0x0c0a, 51, 1),    // Write PIN Type
    known(0x0c0d, 53, 5),    // Read Stored Link Key
    known(0x0c12, 55, 3),    // Delete Stored Link Key
    known(0x0c13, 56, 1),    // Write Local Name
    known(0x0c14, 57, 249),  // Read Local Name
    known(0x0c16, 59, 1),    // Write Connection Accept Timeout
    known(0x0c18, 61, 1),    // Write Page Timeout
    known(0x0c19, 62, 2),    // Read Scan Enable
    known(0x0c1a, 63, 1),    // Write Scan Enable
    known(0x0c1b, 64, 5),    // Read Page Scan Activity
    known(0x0c1c, 65, 1),    // Write Page Scan Activity
    known(0x0c1d, 66, 5),    // Read Inquiry Scan Activity
    known(0x0c1e, 67, 1),    // Write Inquiry Scan Activity
    known(0x0c1f, 68, 2),    // Read Authentication Enable
    known(0x0c23, 72, 4),    // Read Class of Device
    known(0x0c24, 73, 1),    // Write Class of Device
    known(0x0c25, 74, 3),    // Read Voice Setting
    known(0x0c26, 75, 1),    // Write Voice Setting
    known(0x0c31, 85, 1),    // Set Controller To Host Flow Control
    known(0x0c33, 86, 1),    // Host Buffer Size
    known(0x0c44, 102, 2),   // Read Inquiry Mode
    known(0x0c45, 103, 1),   // Write Inquiry Mode
    known(0x0c46, 104, 2),   // Read Page Scan Type
    known(0x0c51, 136, 242), // Read Extended Inquiry Response
    known(0x0c52, 137, 1),   // Write Extended Inquiry Response
    known(0x0c55, 141, 2),   // Read Simple Pairing Mode
    known(0x0c56, 142, 1),   // Write Simple Pairing Mode
    known(0x0c58, 144, 2),   // Read Inquiry Response Transmit Power Level
    known(0x0c5a, 146, 2),   // Read Default Erroneous Data Reporting
    known(0x0c5b, 147, 1),   // Write Default Erroneous Data Reporting
    known(0x0c63, 178, 1),   // Set Event Mask Page 2
    known(0x0c6c, 197, 3),   // Read LE Host Support
    known(0x0c6d, 198, 1),   // Write LE Host Support
    known(0x0c79, 258, 2),   // Read Secure Connections Host Support
    known(0x0c7a, 259, 1),   // Write Secure Connections Host Support
    known(0x1001, 115, 9),   // Read Local Version Information
    unlisted(0x1002, 65),    // Read Local Supported Commands
    known(0x1003, 117, 9),   // Read Local Supported Features
    known(0x1004, 118, 11),  // Read Local Extended Features
    known(0x1005, 119, 8),   // Read Buffer Size
    known(0x1009, 121, 7),   // Read BD_ADDR
    known(0x100b, 237, 3),   // Read Local Supported Codecs (no codecs)
    known(0x2001, 200, 1),   // LE Set Event Mask
    known(0x2002, 201, 4),   // LE Read Buffer Size
    known(0x2003, 202, 9),   // LE Read Local Supported Features
    known(0x2005, 204, 1),   // LE Set Random Address
    known(0x2006, 205, 1),   // LE Set Advertising Parameters
    known(0x2007, 206, 2),   // LE Read Advertising Physical Channel Tx Power
    known(0x2008, 207, 1),   // LE Set Advertising Data
    known(0x2009, 208, 1),   // LE Set Scan Response Data
    known(0x200a, 209, 1),   // LE Set Advertising Enable
    known(0x200b, 210, 1),   // LE Set Scan Parameters
    known(0x200c, 211, 1),   // LE Set Scan Enable
    known(0x200f, 214, 2),   // LE Read Filter Accept List Size
    known(0x2018, 223, 9),   // LE Rand
    known(0x201c, 227, 9),   // LE Read Supported States
    unlisted(0x2023, 5),     // LE Read Suggested Default Data Length
    unlisted(0x2024, 1),     // LE Write Suggested Default Data Length
    known(0x2029, 277, 1),   // LE Clear Resolving List
    known(0x202a, 278, 2),   // LE Read Resolving List Size
    unlisted(0x202f, 9),     // LE Read Maximum Data Length
];

/// The entry of [`KNOWN`] for `opcode`.
pub fn lookup(opcode: u16) -> Option<&'static Known> {
    KNOWN.iter().find(|k| k.opcode == opcode)
}

/// The map Read Local Supported Commands answers: the bit of each command in [`KNOWN`] that has
/// one.
pub fn supported_commands() -> [u8; 64] {
    let mut map = [0u8; 64];
    for bit in KNOWN.iter().filter_map(|k| k.bit) {
        if let Some(octet) = map.get_mut(usize::from(bit / 8)) {
            *octet |= 1 << (bit % 8);
        }
    }
    map
}

/// The status of a write of a setting the model has one value of, 0, the value that asks nothing
/// of it: success for 0; Unsupported Feature or Parameter Value for another value the
/// specification defines (up to `last`), which would ask the model for what it does not do;
/// Invalid HCI Command Parameters for a value it reserves.
fn zero_only(value: u8, last: u8) -> u8 {
    match value {
        0 => SUCCESS,
        v if v <= last => UNSUPPORTED_VALUE,
        _ => INVALID_PARAMETERS,
    }
}

/// What answering a command did, beside its answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effect {
    /// Nothing beside the answer.
    None,
    /// The controller went back to its state after a reset (HCI Reset).
    Reset,
    /// An inquiry runs, of this length, in units of 1.28 s.
    Inquiry(u8),
    /// A command the model does not know.
    Unknown,
}

/// The controller's state: what the host wrote that the model answers back.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Controller {
    /// The address it answers.
    pub address: [u8; 6],
    /// Whether an inquiry runs.
    pub inquiring: bool,
    name: Vec<u8>,
    scan_enable: u8,
    class: [u8; 3],
    simple_pairing: u8,
    le_host: [u8; 2],
    secure_connections: u8,
    /// Write Default Erroneous Data Reporting's value, disabled (0) or enabled (1), which Read
    /// Default Erroneous Data Reporting answers.
    pub erroneous_data_reporting: u8,
    inquiry_mode: u8,
    link_policy: [u8; 2],
    voice: [u8; 2],
    inquiry_response: Vec<u8>,
    /// Write Page Scan Activity's interval and window, which Read Page Scan Activity answers.
    page_scan_activity: [u8; 4],
    /// Write Inquiry Scan Activity's interval and window, which Read Inquiry Scan Activity answers.
    inquiry_scan_activity: [u8; 4],
    /// LE Write Suggested Default Data Length's octets and time, which LE Read Suggested Default
    /// Data Length answers.
    le_default_data_length: [u8; 4],
    /// The state LE Rand's answers come from.
    rand: u64,
}

impl Controller {
    /// A controller at power-on, with the address `address`.
    pub fn new(address: [u8; 6]) -> Controller {
        Controller {
            address,
            inquiring: false,
            name: vec![0; 248],
            scan_enable: 0,
            class: [0; 3],
            simple_pairing: 0,
            le_host: [0; 2],
            secure_connections: 0,
            erroneous_data_reporting: 0,
            inquiry_mode: 0,
            link_policy: [0; 2],
            voice: [0x60, 0x00],
            inquiry_response: vec![0; 241],
            // The specification's defaults: page scan every 0x0800 slots, inquiry scan every
            // 0x1000, each for 0x0012; 27 octets in 328 µs.
            page_scan_activity: [0x00, 0x08, 0x12, 0x00],
            inquiry_scan_activity: [0x00, 0x10, 0x12, 0x00],
            le_default_data_length: [0x1b, 0x00, 0x48, 0x01],
            rand: u64::from_le_bytes([
                address[0], address[1], address[2], address[3], address[4], address[5], 0x5a, 0xa5,
            ]),
        }
    }

    /// Back to the state after HCI Reset: every setting at its default, the address kept.
    pub fn reset(&mut self) {
        *self = Controller::new(self.address);
    }

    /// The answer to the command `opcode` with `params`: the Command Complete event's return
    /// parameters, status first, or Inquiry's status, and what answering it did.
    pub fn command(&mut self, opcode: u16, params: &[u8]) -> (Vec<u8>, Effect) {
        let Some(known) = lookup(opcode) else {
            return (vec![UNKNOWN_COMMAND], Effect::Unknown);
        };
        let mut out = vec![0u8; known.returns];
        // The status is success (0) unless the command's answer sets another.
        let effect = self.standard(opcode, params, &mut out);
        (out, effect)
    }

    /// A known standard command: fills `out`'s return parameters after the status, and keeps
    /// what a write sets.
    fn standard(&mut self, opcode: u16, params: &[u8], out: &mut [u8]) -> Effect {
        let p = |i: usize| params.get(i).copied().unwrap_or(0);
        let mut put = |at: usize, bytes: &[u8]| {
            for (i, b) in bytes.iter().enumerate() {
                if let Some(slot) = out.get_mut(at + i) {
                    *slot = *b;
                }
            }
        };
        match opcode {
            RESET => {
                self.reset();
                return Effect::Reset;
            }
            INQUIRY => {
                // The LAPs of the inquiry access codes are 0x9e8b00 to 0x9e8b3f, and an inquiry
                // is 1 to 0x30 units long.
                let valid = p(0) <= 0x3f && [p(1), p(2)] == [0x8b, 0x9e];
                if !valid || !(1..=0x30).contains(&p(3)) {
                    put(0, &[INVALID_PARAMETERS]);
                } else if self.inquiring {
                    put(0, &[DISALLOWED]);
                } else {
                    self.inquiring = true;
                    return Effect::Inquiry(p(3));
                }
            }
            INQUIRY_CANCEL => {
                if !std::mem::take(&mut self.inquiring) {
                    put(0, &[DISALLOWED]);
                }
            }
            0x080e => put(1, &self.link_policy),
            0x080f => self.link_policy = [p(0), p(1)],
            0x0c13 => {
                self.name = (0..248).map(p).collect();
            }
            0x0c14 => put(1, &self.name),
            0x0c19 => put(1, &[self.scan_enable]),
            0x0c1a => self.scan_enable = p(0),
            0x0c31 => {
                // Flow control on (1 to 3) would oblige the model to honour the host's buffer
                // credits, which it does not.
                put(0, &[zero_only(p(0), 0x03)]);
            }
            0x0c5a => put(1, &[self.erroneous_data_reporting]),
            0x0c5b => {
                // Both defined values are kept: enabled (1) asks the controller to set the
                // Packet_Status_Flag of the HCI Synchronous Data packets it sends (Core spec, Vol
                // 4 Part E, 5.4.3), and the model sends none, as it carries no synchronous data.
                // The day it does, enabled reporting must set that flag as the specification
                // says; the test no_synchronous_transport holds this and fails then.
                let status = if p(0) <= 0x01 {
                    SUCCESS
                } else {
                    INVALID_PARAMETERS
                };
                if status == SUCCESS {
                    self.erroneous_data_reporting = p(0);
                }
                put(0, &[status]);
            }
            0x0c1b => put(1, &self.page_scan_activity),
            0x0c1c => self.page_scan_activity = [p(0), p(1), p(2), p(3)],
            0x0c1d => put(1, &self.inquiry_scan_activity),
            0x0c1e => self.inquiry_scan_activity = [p(0), p(1), p(2), p(3)],
            0x0c23 => put(1, &self.class),
            0x0c24 => self.class = [p(0), p(1), p(2)],
            0x0c25 => put(1, &self.voice),
            0x0c26 => self.voice = [p(0), p(1)],
            0x0c44 => put(1, &[self.inquiry_mode]),
            0x0c45 => self.inquiry_mode = p(0),
            0x0c51 => put(1, &self.inquiry_response),
            0x0c52 => self.inquiry_response = (0..241).map(p).collect(),
            0x0c55 => put(1, &[self.simple_pairing]),
            0x0c56 => self.simple_pairing = p(0),
            0x0c6c => put(1, &self.le_host),
            0x0c6d => self.le_host = [p(0), p(1)],
            0x0c79 => put(1, &[self.secure_connections]),
            0x0c7a => self.secure_connections = p(0),
            0x1001 => {
                let [rev_lo, rev_hi] = identity::HCI_REVISION.to_le_bytes();
                let [co_lo, co_hi] = identity::COMPANY.to_le_bytes();
                let [sub_lo, sub_hi] = identity::LMP_SUBVERSION.to_le_bytes();
                put(
                    1,
                    &[
                        identity::HCI_VERSION,
                        rev_lo,
                        rev_hi,
                        identity::LMP_VERSION,
                        co_lo,
                        co_hi,
                        sub_lo,
                        sub_hi,
                    ],
                );
            }
            0x1002 => put(1, &supported_commands()),
            0x1003 => put(1, &identity::FEATURES),
            0x1004 => {
                let page = p(0);
                put(1, &[page, identity::MAX_FEATURE_PAGE]);
                match page {
                    0 => put(3, &identity::FEATURES),
                    1 => put(3, &[self.host_features()]),
                    _ => {}
                }
            }
            0x1005 => {
                let (acl_len, acl_n) = identity::ACL_BUFFERS;
                let (sco_len, sco_n) = identity::SCO_BUFFERS;
                put(1, &acl_len.to_le_bytes());
                put(3, &[sco_len]);
                put(4, &acl_n.to_le_bytes());
                put(6, &sco_n.to_le_bytes());
            }
            READ_BD_ADDR => put(1, &self.address),
            0x2002 => {
                let (len, n) = identity::LE_BUFFERS;
                put(1, &len.to_le_bytes());
                put(3, &[n]);
            }
            0x2003 => put(1, &identity::LE_FEATURES),
            0x2007 => put(1, &identity::LE_ADVERTISING_TX_POWER.to_le_bytes()),
            0x200f | 0x202a => put(1, &[identity::LE_LIST_SIZE]),
            0x2018 => {
                // A sequence that differs from one answer to the next (xorshift).
                let mut x = self.rand;
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                self.rand = x;
                put(1, &x.to_le_bytes());
            }
            0x201c => put(1, &identity::LE_STATES),
            0x2023 => put(1, &self.le_default_data_length),
            0x2024 => self.le_default_data_length = [p(0), p(1), p(2), p(3)],
            0x202f => {
                let (octets, time) = identity::LE_MAX_DATA;
                for at in [1, 5] {
                    put(at, &octets.to_le_bytes());
                    put(at + 2, &time.to_le_bytes());
                }
            }
            _ => {}
        }
        Effect::None
    }

    /// The host's features, page 1 of the extended features: secure simple pairing, LE, and
    /// secure connections, as the host last wrote them.
    fn host_features(&self) -> u8 {
        let mut f = 0;
        if self.simple_pairing != 0 {
            f |= 0x01;
        }
        if self.le_host[0] != 0 {
            f |= 0x02;
        }
        if self.secure_connections != 0 {
            f |= 0x08;
        }
        f
    }
}

/// The H4 bytes of the event that answers `opcode` with `returns`: Command Status for Inquiry,
/// Command Complete for any other.
pub fn answer(opcode: u16, returns: &[u8]) -> Vec<u8> {
    if opcode != INQUIRY {
        return complete(opcode, returns);
    }
    let status = returns.first().copied().unwrap_or(SUCCESS);
    let [lo, hi] = opcode.to_le_bytes();
    super::h4::event(COMMAND_STATUS, &[status, 1, lo, hi])
}

/// The H4 bytes of the Inquiry Complete event.
pub fn inquiry_complete() -> Vec<u8> {
    super::h4::event(INQUIRY_COMPLETE, &[SUCCESS])
}

/// The H4 bytes of the Command Complete event that answers `opcode` with `returns`.
pub fn complete(opcode: u16, returns: &[u8]) -> Vec<u8> {
    let mut params = Vec::with_capacity(returns.len() + 3);
    params.push(1);
    params.extend_from_slice(&opcode.to_le_bytes());
    params.extend_from_slice(returns);
    super::h4::event(COMMAND_COMPLETE, &params)
}
