//! The commands the controller answers, and how. Every command gets a Command Complete event
//! (volume 4, part E, 7.7.14): its opcode, then its return parameters, a status byte first.
//!
//! - A standard command in [`KNOWN`] gets a status of success and return parameters of the
//!   length the specification gives it: the controller's identity and fixed values for the reads,
//!   what the host last wrote for the reads of a setting it writes, zeros for the rest. Set
//!   Controller To Host Flow Control takes only off (0), the value that asks nothing of the
//!   model, and refuses another (`zero_only`); Write Default Erroneous Data Reporting takes
//!   either defined value, which Read Default Erroneous Data Reporting answers. Each known
//!   command's bit, where the specification's table has one (Read Local Supported Commands has
//!   none), is set in the map Read Local Supported Commands answers, and no other bit is.
//! - Any other standard command gets the status Unknown HCI Command (0x01) and nothing else.
//! - A vendor command (group 0x3f) gets a status of success. The model acts on four: the read of
//!   its configuration, which it answers ([`super::identity::VENDOR_CONFIG`]); the read of one
//!   kind of its information ([`VENDOR_FCFE`]), which it answers by the kind the parameter byte
//!   asks for, three bytes past the status: [`FCFE_MODE_ANSWER`] for [`FCFE_KIND_MODE`], the
//!   kind and two zeros for any other ([`Effect::FcfeKind`]); the write of its address, which it
//!   keeps until the controller next restarts; and the launch of a downloaded patch, after which
//!   it restarts, as a chip does. It acts on no other: the patch's download, the line's speed,
//!   sleep, audio routing and whatever else the host sends are acknowledged only
//!   ([`Effect::Acknowledged`]), with the status alone.

use super::identity;

/// The group of a vendor command's opcode (its top 6 bits).
pub const VENDOR_GROUP: u16 = 0x3f;

/// The vendor command that writes the controller's address.
pub const VENDOR_WRITE_ADDRESS: u16 = 0xfc01;

/// The vendor command that writes a block of a downloaded patch: a 4-byte address, then the
/// block.
pub const VENDOR_WRITE_PATCH: u16 = 0xfc4c;

/// The vendor command that starts a downloaded patch, after which the chip restarts.
pub const VENDOR_LAUNCH_PATCH: u16 = 0xfc4e;

/// The vendor command that reads the controller's configuration.
pub const VENDOR_READ_CONFIG: u16 = 0xfc79;

/// The vendor command that reads one kind of the controller's information: its one parameter
/// byte is the kind asked for. The answer's three bytes past the status are the kind, a byte
/// the host reads for every kind, and the kind's value.
pub const VENDOR_FCFE: u16 = 0xfcfe;

/// The kind of [`VENDOR_FCFE`] answer that reads the controller's current mode.
pub const FCFE_KIND_MODE: u8 = 0x04;

/// The model's answer to [`VENDOR_FCFE`] for [`FCFE_KIND_MODE`], past the status: the kind, a
/// zero, and mode 2, the plain mode, the only one the model's controller has.
pub const FCFE_MODE_ANSWER: [u8; 3] = [FCFE_KIND_MODE, 0x00, 0x02];

/// The status of success.
pub const SUCCESS: u8 = 0x00;

/// The status of a command the controller does not know.
pub const UNKNOWN_COMMAND: u8 = 0x01;

/// The status Unsupported Feature or Parameter Value.
pub const UNSUPPORTED_VALUE: u8 = 0x11;

/// The status Invalid HCI Command Parameters.
pub const INVALID_PARAMETERS: u8 = 0x12;

/// The code of the Command Complete event.
pub const COMMAND_COMPLETE: u8 = 0x0e;

/// HCI Reset.
pub const RESET: u16 = 0x0c03;

/// A standard command the model answers: its opcode, its bit in the map of supported commands
/// (octet × 8 + bit), and the length of its return parameters, the status byte included.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Known {
    /// The opcode.
    pub opcode: u16,
    /// Its bit in the supported commands' map, or None for a command the map has no bit for.
    pub bit: Option<u16>,
    /// The length of its return parameters, status included.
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

/// One entry of [`KNOWN`] that the map of supported commands has no bit for.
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
    known(0x2023, 271, 5),   // LE Read Suggested Default Data Length
    known(0x2024, 272, 1),   // LE Write Suggested Default Data Length
    known(0x2029, 277, 1),   // LE Clear Resolving List
    known(0x202a, 278, 2),   // LE Read Resolving List Size
    known(0x202f, 283, 9),   // LE Read Maximum Data Length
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

/// Whether `opcode` is a vendor command's.
pub fn is_vendor(opcode: u16) -> bool {
    opcode >> 10 == VENDOR_GROUP
}

/// What answering a command did, beside its answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effect {
    /// Nothing beside the answer.
    None,
    /// The controller went back to its state after a reset (HCI Reset).
    Reset,
    /// The controller restarted, as a chip does after its patch's launch: back to its state at
    /// power-on, its configured address with it.
    Restarted,
    /// A vendor command the model acknowledged without acting on it.
    Acknowledged,
    /// An answer to [`VENDOR_FCFE`] for a kind the model has no value for, this one: the kind
    /// and two zeros past the status.
    FcfeKind(u8),
    /// A write of Set Controller To Host Flow Control or Write Default Erroneous Data Reporting:
    /// the value the host sent.
    Setting(u8),
    /// An answer to Read Local Extended Features for this page, which depends on the page the
    /// host asks for: the device logs its bytes at the page's first ask.
    FeaturesPage(u8),
    /// A block of a downloaded patch, of this many bytes, which the model dropped.
    PatchBlock(usize),
    /// A command the model does not know.
    Unknown,
}

/// The controller's state: what the host wrote that the model answers back.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Controller {
    /// The address it was made with, which a restart goes back to.
    configured: [u8; 6],
    /// The address it answers.
    pub address: [u8; 6],
    name: Vec<u8>,
    scan_enable: u8,
    class: [u8; 3],
    simple_pairing: u8,
    le_host: [u8; 2],
    secure_connections: u8,
    /// Set Controller To Host Flow Control's Flow_Control_Enable: 0, off, the only value the
    /// model accepts.
    pub flow_control: u8,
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
            configured: address,
            address,
            name: vec![0; 248],
            scan_enable: 0,
            class: [0; 3],
            simple_pairing: 0,
            le_host: [0; 2],
            secure_connections: 0,
            flow_control: 0,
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
        let address = self.address;
        *self = Controller {
            address,
            ..Controller::new(self.configured)
        };
    }

    /// Back to the state at power-on: the address too.
    pub fn restart(&mut self) {
        *self = Controller::new(self.configured);
    }

    /// The answer to the command `opcode` with `params`: the Command Complete event's return
    /// parameters, status first, and what answering it did.
    pub fn command(&mut self, opcode: u16, params: &[u8]) -> (Vec<u8>, Effect) {
        if is_vendor(opcode) {
            return self.vendor(opcode, params);
        }
        let Some(known) = lookup(opcode) else {
            return (vec![UNKNOWN_COMMAND], Effect::Unknown);
        };
        let mut out = vec![0u8; known.returns];
        // The status is success (0) unless the command's answer sets another.
        let effect = self.standard(opcode, params, &mut out);
        (out, effect)
    }

    /// A vendor command's answer.
    fn vendor(&mut self, opcode: u16, params: &[u8]) -> (Vec<u8>, Effect) {
        match opcode {
            VENDOR_READ_CONFIG => {
                let mut out = vec![SUCCESS];
                out.extend_from_slice(&identity::VENDOR_CONFIG);
                (out, Effect::None)
            }
            VENDOR_WRITE_ADDRESS if params.len() >= 6 => {
                self.address.copy_from_slice(&params[..6]);
                (vec![SUCCESS], Effect::None)
            }
            VENDOR_LAUNCH_PATCH => (vec![SUCCESS], Effect::Restarted),
            VENDOR_WRITE_PATCH => (
                vec![SUCCESS],
                Effect::PatchBlock(params.len().saturating_sub(4)),
            ),
            VENDOR_FCFE => match params.first().copied().unwrap_or(0) {
                FCFE_KIND_MODE => {
                    let mut out = vec![SUCCESS];
                    out.extend_from_slice(&FCFE_MODE_ANSWER);
                    (out, Effect::None)
                }
                kind => (vec![SUCCESS, kind, 0, 0], Effect::FcfeKind(kind)),
            },
            _ => (vec![SUCCESS], Effect::Acknowledged),
        }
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
                let status = zero_only(p(0), 0x03);
                if status == SUCCESS {
                    self.flow_control = p(0);
                }
                put(0, &[status]);
                return Effect::Setting(p(0));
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
                return Effect::Setting(p(0));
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
                return Effect::FeaturesPage(page);
            }
            0x1005 => {
                let (acl_len, acl_n) = identity::ACL_BUFFERS;
                let (sco_len, sco_n) = identity::SCO_BUFFERS;
                put(1, &acl_len.to_le_bytes());
                put(3, &[sco_len]);
                put(4, &acl_n.to_le_bytes());
                put(6, &sco_n.to_le_bytes());
            }
            0x1009 => put(1, &self.address),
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

/// The H4 bytes of the Command Complete event that answers `opcode` with `returns`.
pub fn complete(opcode: u16, returns: &[u8]) -> Vec<u8> {
    let mut params = Vec::with_capacity(returns.len() + 3);
    params.push(1);
    params.extend_from_slice(&opcode.to_le_bytes());
    params.extend_from_slice(returns);
    super::h4::event(COMMAND_COMPLETE, &params)
}
