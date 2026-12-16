//! The HCI the arbiter reads and writes (Core specification, volume 4, part E): opcodes, event
//! codes, statuses, and the fields of packets, read so that a short or malformed packet from any
//! end reads as zeros rather than panicking.

pub use reims_vgpu_wireless::bluetooth::h4::{ACL, COMMAND, EVENT, ISO, SCO};

/// The status of success.
pub const SUCCESS: u8 = 0x00;
/// The status Unknown HCI Command.
pub const UNKNOWN_COMMAND: u8 = 0x01;
/// The status Unknown Connection Identifier.
pub const UNKNOWN_CONNECTION: u8 = 0x02;
/// The status ACL Connection Already Exists.
pub const ACL_EXISTS: u8 = 0x0b;
/// The status Command Disallowed.
pub const COMMAND_DISALLOWED: u8 = 0x0c;
/// The status Invalid HCI Command Parameters.
pub const INVALID_PARAMETERS: u8 = 0x12;

/// The event Disconnection Complete.
pub const DISCONNECTION_COMPLETE: u8 = 0x05;
/// The event Connection Complete (a BR/EDR link's).
pub const CONNECTION_COMPLETE: u8 = 0x03;
/// The event Connection Request (a BR/EDR peer's page of R).
pub const CONNECTION_REQUEST: u8 = 0x04;
/// The event Synchronous Connection Complete (a SCO or eSCO link's).
pub const SYNC_CONNECTION_COMPLETE: u8 = 0x2c;
/// The event Encryption Change (v1).
pub const ENCRYPTION_CHANGE: u8 = 0x08;
/// The event Read Remote Supported Features Complete.
pub const READ_REMOTE_FEATURES_COMPLETE: u8 = 0x0b;
/// The event Read Remote Version Information Complete.
pub const READ_REMOTE_VERSION_COMPLETE: u8 = 0x0c;
/// The event Command Complete.
pub const COMMAND_COMPLETE: u8 = 0x0e;
/// The event Command Status.
pub const COMMAND_STATUS: u8 = 0x0f;
/// The event Number Of Completed Packets.
pub const NUMBER_OF_COMPLETED_PACKETS: u8 = 0x13;
/// The event Encryption Key Refresh Complete.
pub const ENCRYPTION_KEY_REFRESH_COMPLETE: u8 = 0x30;
/// The event Authenticated Payload Timeout Expired.
pub const AUTHENTICATED_PAYLOAD_TIMEOUT_EXPIRED: u8 = 0x57;
/// The event Encryption Change (v2).
pub const ENCRYPTION_CHANGE_V2: u8 = 0x59;
/// The LE Meta event, whose first parameter is its subevent code.
pub const LE_META: u8 = 0x3e;

// BR/EDR's events about a link, each naming its handle (volume 4, part E, 7.7): the first
// eleven after their status, the last five first.

/// The event Authentication Complete.
pub const AUTHENTICATION_COMPLETE: u8 = 0x06;
/// The event Change Connection Link Key Complete.
pub const CHANGE_LINK_KEY_COMPLETE: u8 = 0x09;
/// The event Link Key Type Changed.
pub const LINK_KEY_TYPE_CHANGED: u8 = 0x0a;
/// The event QoS Setup Complete.
pub const QOS_SETUP_COMPLETE: u8 = 0x0d;
/// The event Mode Change.
pub const MODE_CHANGE: u8 = 0x14;
/// The event Read Clock Offset Complete.
pub const CLOCK_OFFSET_COMPLETE: u8 = 0x1c;
/// The event Connection Packet Type Changed.
pub const PACKET_TYPE_CHANGED: u8 = 0x1d;
/// The event Flow Specification Complete.
pub const FLOW_SPECIFICATION_COMPLETE: u8 = 0x21;
/// The event Read Remote Extended Features Complete.
pub const REMOTE_EXTENDED_FEATURES_COMPLETE: u8 = 0x23;
/// The event Synchronous Connection Changed.
pub const SYNC_CONNECTION_CHANGED: u8 = 0x2d;
/// The event Sniff Subrating.
pub const SNIFF_SUBRATING: u8 = 0x2e;
/// The event Flush Occurred.
pub const FLUSH_OCCURRED: u8 = 0x11;
/// The event Max Slots Change.
pub const MAX_SLOTS_CHANGE: u8 = 0x1b;
/// The event QoS Violation.
pub const QOS_VIOLATION: u8 = 0x1e;
/// The event Link Supervision Timeout Changed.
pub const SUPERVISION_TIMEOUT_CHANGED: u8 = 0x38;
/// The event Enhanced Flush Complete.
pub const ENHANCED_FLUSH_COMPLETE: u8 = 0x39;

// BR/EDR's events about a peer, each naming its address (volume 4, part E, 7.7): Role Change
// and Simple Pairing Complete after their status, the rest first.

/// The event Role Change.
pub const ROLE_CHANGE: u8 = 0x12;
/// The event PIN Code Request.
pub const PIN_CODE_REQUEST: u8 = 0x16;
/// The event Link Key Request.
pub const LINK_KEY_REQUEST: u8 = 0x17;
/// The event Link Key Notification.
pub const LINK_KEY_NOTIFICATION: u8 = 0x18;
/// The event IO Capability Request.
pub const IO_CAPABILITY_REQUEST: u8 = 0x31;
/// The event IO Capability Response.
pub const IO_CAPABILITY_RESPONSE: u8 = 0x32;
/// The event User Confirmation Request.
pub const USER_CONFIRMATION_REQUEST: u8 = 0x33;
/// The event User Passkey Request.
pub const USER_PASSKEY_REQUEST: u8 = 0x34;
/// The event Remote OOB Data Request.
pub const REMOTE_OOB_DATA_REQUEST: u8 = 0x35;
/// The event Simple Pairing Complete.
pub const SIMPLE_PAIRING_COMPLETE: u8 = 0x36;
/// The event User Passkey Notification.
pub const USER_PASSKEY_NOTIFICATION: u8 = 0x3b;
/// The event Keypress Notification.
pub const KEYPRESS_NOTIFICATION: u8 = 0x3c;
/// The event Remote Host Supported Features Notification.
pub const REMOTE_HOST_FEATURES: u8 = 0x3d;

/// The highest valid Connection_Handle: a handle is 12 bits, and 0xF00 to 0xFFF are reserved
/// (volume 4, part E, 5.4.2).
pub const MAX_HANDLE: u16 = 0x0eff;

/// The opcode of HCI Reset.
pub const RESET: u16 = 0x0c03;

/// The group of a vendor command's opcode (its top 6 bits).
pub const VENDOR_GROUP: u16 = 0x3f;

/// The group of an LE command's opcode.
pub const LE_GROUP: u16 = 0x08;

/// The group (OGF) of `opcode`, its top 6 bits.
pub fn group(opcode: u16) -> u16 {
    opcode.wrapping_shr(10)
}

/// The byte at `at` of `b`, or 0 past its end.
pub fn u8_at(b: &[u8], at: usize) -> u8 {
    b.get(at).copied().unwrap_or(0)
}

/// The little-endian `u16` at `at` of `b`, zero past its end.
pub fn u16_at(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([u8_at(b, at), u8_at(b, at.saturating_add(1))])
}

/// The Connection_Handle at `at` of `b`: the low 12 bits of the `u16` there.
pub fn handle_at(b: &[u8], at: usize) -> u16 {
    u16_at(b, at) & 0x0fff
}

/// A command a stack sent, as the arbiter reads it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Command {
    /// Its opcode.
    pub opcode: u16,
    /// Its parameters.
    pub params: Vec<u8>,
}

impl Command {
    /// The command whose header and parameters are `bytes` (an H4 command packet, its kind byte
    /// left out). The parameters are what follows the header, however long its length says.
    pub fn parse(bytes: &[u8]) -> Command {
        Command {
            opcode: u16_at(bytes, 0),
            params: bytes.get(3..).map(<[u8]>::to_vec).unwrap_or_default(),
        }
    }

    /// Its H4 bytes, kind byte first.
    pub fn h4(&self) -> Vec<u8> {
        let params = self.params.get(..self.params.len().min(255)).unwrap_or(&[]);
        let mut out = Vec::with_capacity(params.len().saturating_add(4));
        out.push(COMMAND);
        out.extend_from_slice(&self.opcode.to_le_bytes());
        out.push(u8::try_from(params.len()).unwrap_or(u8::MAX));
        out.extend_from_slice(params);
        out
    }
}

/// An event, as the arbiter reads it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Event {
    /// Its code.
    pub code: u8,
    /// Its parameters.
    pub params: Vec<u8>,
}

impl Event {
    /// The event whose header and parameters are `bytes` (an H4 event packet, its kind byte left
    /// out).
    pub fn parse(bytes: &[u8]) -> Event {
        Event {
            code: u8_at(bytes, 0),
            params: bytes.get(2..).map(<[u8]>::to_vec).unwrap_or_default(),
        }
    }

    /// Its H4 bytes, kind byte first, at most 255 parameters.
    pub fn h4(&self) -> Vec<u8> {
        reims_vgpu_wireless::bluetooth::h4::event(self.code, &self.params)
    }
}

/// The H4 bytes of a Command Complete for `opcode` with `returns` (the status first), allowing
/// one more command.
pub fn command_complete(opcode: u16, returns: &[u8]) -> Vec<u8> {
    let mut params = Vec::with_capacity(returns.len().saturating_add(3));
    params.push(1);
    params.extend_from_slice(&opcode.to_le_bytes());
    params.extend_from_slice(returns);
    reims_vgpu_wireless::bluetooth::h4::event(COMMAND_COMPLETE, &params)
}

/// The H4 bytes of a Command Status for `opcode` with `status`, allowing one more command.
pub fn command_status(opcode: u16, status: u8) -> Vec<u8> {
    let [lo, hi] = opcode.to_le_bytes();
    reims_vgpu_wireless::bluetooth::h4::event(COMMAND_STATUS, &[status, 1, lo, hi])
}

/// Whether a controller answers `opcode` with a Command Status, its result coming later in an
/// event of its own, rather than with a Command Complete (volume 4, part E, 7: each command's
/// "Event(s) generated"). The commands a stack can send that the arbiter may refuse.
pub fn answered_by_status(opcode: u16) -> bool {
    matches!(
        opcode,
        0x0401 // Inquiry
            | 0x0405 // Create Connection
            | 0x0406 // Disconnect
            | 0x0409 // Accept Connection Request
            | 0x040a // Reject Connection Request
            | 0x040f // Change Connection Packet Type
            | 0x0411 // Authentication Requested
            | 0x0413 // Set Connection Encryption
            | 0x0415 // Change Connection Link Key
            | 0x0419 // Remote Name Request
            | 0x041b // Read Remote Supported Features
            | 0x041c // Read Remote Extended Features
            | 0x041d // Read Remote Version Information
            | 0x041f // Read Clock Offset
            | 0x0428 // Setup Synchronous Connection
            | 0x0429 // Accept Synchronous Connection Request
            | 0x042a // Reject Synchronous Connection Request
            | 0x043d // Enhanced Setup Synchronous Connection
            | 0x043e // Enhanced Accept Synchronous Connection Request
            | 0x0801 // Hold Mode
            | 0x0803 // Sniff Mode
            | 0x0804 // Exit Sniff Mode
            | 0x0805 // Park State
            | 0x0806 // Exit Park State
            | 0x0807 // QoS Setup
            | 0x080b // Switch Role
            | 0x0810 // Flow Specification
            | 0x0c53 // Refresh Encryption Key
            | 0x0c5f // Enhanced Flush
            | 0x200d // LE Create Connection
            | 0x2013 // LE Connection Update
            | 0x2016 // LE Read Remote Features
            | 0x2019 // LE Enable Encryption
            | 0x2025 // LE Read Local P-256 Public Key
            | 0x2026 // LE Generate DHKey
            | 0x2032 // LE Set PHY
            | 0x2043 // LE Extended Create Connection
            | 0x2044 // LE Periodic Advertising Create Sync
            | 0x205e // LE Generate DHKey (v2)
    )
}

/// The H4 bytes of the answer a controller gives `opcode` when it fails with `status`: a
/// Command Status for a command answered by one ([`answered_by_status`]), else a Command
/// Complete with the status alone.
pub fn refusal(opcode: u16, status: u8) -> Vec<u8> {
    if answered_by_status(opcode) {
        command_status(opcode, status)
    } else {
        command_complete(opcode, &[status])
    }
}

/// Whether a controller's Command Complete for `opcode` returns the peer's address after its
/// status (volume 4, part E, 7.1 and 7.3: each command's return parameters).
fn returns_address(opcode: u16) -> bool {
    matches!(
        opcode,
        0x0408 // Create Connection Cancel
            | 0x040b // Link Key Request Reply
            | 0x040c // Link Key Request Negative Reply
            | 0x040d // PIN Code Request Reply
            | 0x040e // PIN Code Request Negative Reply
            | 0x041a // Remote Name Request Cancel
            | 0x042b // IO Capability Request Reply
            | 0x042c // User Confirmation Request Reply
            | 0x042d // User Confirmation Request Negative Reply
            | 0x042e // User Passkey Request Reply
            | 0x042f // User Passkey Request Negative Reply
            | 0x0430 // Remote OOB Data Request Reply
            | 0x0433 // Remote OOB Data Request Negative Reply
            | 0x0434 // IO Capability Request Negative Reply
            | 0x0445 // Remote OOB Extended Data Request Reply
            | 0x0c60 // Send Keypress Notification
    )
}

/// The H4 bytes of the answer a controller gives `command` when it fails with `status`: as
/// [`refusal`], with the peer's address the command names after the status where the
/// controller's Command Complete returns it.
pub fn refusal_of(command: &Command, status: u8) -> Vec<u8> {
    if answered_by_status(command.opcode) || !returns_address(command.opcode) {
        return refusal(command.opcode, status);
    }
    let mut returns = vec![status];
    returns.extend_from_slice(&peer_at(&command.params, 0));
    command_complete(command.opcode, &returns)
}

/// The BD_ADDR at `at` of `b`, zeros past its end.
pub fn peer_at(b: &[u8], at: usize) -> [u8; 6] {
    let mut out = [0u8; 6];
    for (i, byte) in out.iter_mut().enumerate() {
        *byte = u8_at(b, at.saturating_add(i));
    }
    out
}
