//! Where a command's bit lies in the 64 octets of Read Local Supported Commands (volume 4,
//! part E, 6.27), for the commands whose bits the arbiter keeps, clears or tells a stack.
//!
//! Each position is one the Linux host stack itself tests (net/bluetooth), or lies inside a run
//! of LE opcodes whose bits follow one another and whose stack-tested positions fix both ends,
//! or is a row of the specification's table of supported commands ([`SPEC`]). Where two of
//! these give a position, they agree. A command with no position here is never told to the
//! guest, and never cleared for the host.

/// The first run: LE Set Event Mask (0x2001) to LE Test End (0x201f), from bit 200 (octet 25,
/// bit 0), one bit each, the reserved opcode 0x2004 keeping its own. The stack tests 0x2007
/// (octet 25, 0x40), 0x200c, 0x200d, 0x200f and 0x2010 (octet 26: 0x08, 0x10, 0x40, 0x80),
/// 0x2013 and 0x2016 (octet 27: 0x04, 0x20).
const RUN_1: (u16, u16, usize) = (0x2001, 0x201f, 200);

/// The second run: LE Remote Connection Parameter Request Reply (0x2020) to LE Set Privacy Mode
/// (0x204e), from bit 268 (octet 33, bit 4). The stack tests 0x2025 and 0x2026 (octet 34: 0x02,
/// 0x04), 0x2029 and 0x202a (octet 34: 0x20, 0x40), 0x202e (octet 35: 0x04), 0x2041 to 0x2043
/// (octet 37: 0x20, 0x40, 0x80), 0x204b (octet 38: 0x80) and 0x204e (octet 39: 0x04).
const RUN_2: (u16, u16, usize) = (0x2020, 0x204e, 268);

/// Single commands, at the octet and bit the stack tests.
const SINGLE: &[(u16, usize, u8)] = &[
    (0x0406, 0, 0x20),  // Disconnect
    (0x041d, 2, 0x80),  // Read Remote Version Information
    (0x043d, 29, 0x08), // Enhanced Setup Synchronous Connection
    (0x0c0d, 6, 0x20),  // Read Stored Link Key
    (0x0c11, 6, 0x40),  // Write Stored Link Key: between the read's bit and the delete's
    (0x0c12, 6, 0x80),  // Delete Stored Link Key
    (0x0c25, 9, 0x04),  // Read Voice Setting
    (0x0c46, 13, 0x01), // Read Page Scan Type
    (0x0c5a, 18, 0x04), // Read Default Erroneous Data Reporting
    (0x0c5b, 18, 0x08), // Write Default Erroneous Data Reporting
    (0x1408, 20, 0x10), // Read Encryption Key Size
];

/// Rows of the specification's table of supported commands (Bluetooth Core Specification
/// v5.4, volume 4, part E, 6.27), for BR/EDR's commands that the arbiter tells a stack or may:
/// the opcode, the octet and the bit. Each row's command is the one the table names, whose
/// opcode is the one its own section gives (7.1 to 7.5). The table names Setup Synchronous
/// Connection's row Setup_Synchronous_Connection_Request. Read and Write Encryption Mode have
/// no row: the table marks their bits as previously used.
const SPEC: &[(u16, usize, u8)] = &[
    (0x0401, 0, 0),  // Inquiry
    (0x0402, 0, 1),  // Inquiry Cancel
    (0x0403, 0, 2),  // Periodic Inquiry Mode
    (0x0404, 0, 3),  // Exit Periodic Inquiry Mode
    (0x0405, 0, 4),  // Create Connection
    (0x0406, 0, 5),  // Disconnect
    (0x0408, 0, 7),  // Create Connection Cancel
    (0x0409, 1, 0),  // Accept Connection Request
    (0x040a, 1, 1),  // Reject Connection Request
    (0x040b, 1, 2),  // Link Key Request Reply
    (0x040c, 1, 3),  // Link Key Request Negative Reply
    (0x040d, 1, 4),  // PIN Code Request Reply
    (0x040e, 1, 5),  // PIN Code Request Negative Reply
    (0x040f, 1, 6),  // Change Connection Packet Type
    (0x0411, 1, 7),  // Authentication Requested
    (0x0413, 2, 0),  // Set Connection Encryption
    (0x0415, 2, 1),  // Change Connection Link Key
    (0x0419, 2, 3),  // Remote Name Request
    (0x041a, 2, 4),  // Remote Name Request Cancel
    (0x041b, 2, 5),  // Read Remote Supported Features
    (0x041c, 2, 6),  // Read Remote Extended Features
    (0x041d, 2, 7),  // Read Remote Version Information
    (0x041f, 3, 0),  // Read Clock Offset
    (0x0428, 16, 3), // Setup Synchronous Connection
    (0x0429, 16, 4), // Accept Synchronous Connection Request
    (0x042a, 16, 5), // Reject Synchronous Connection Request
    (0x042b, 18, 7), // IO Capability Request Reply
    (0x042c, 19, 0), // User Confirmation Request Reply
    (0x042d, 19, 1), // User Confirmation Request Negative Reply
    (0x042e, 19, 2), // User Passkey Request Reply
    (0x042f, 19, 3), // User Passkey Request Negative Reply
    (0x0430, 19, 4), // Remote OOB Data Request Reply
    (0x0433, 19, 7), // Remote OOB Data Request Negative Reply
    (0x0434, 20, 3), // IO Capability Request Negative Reply
    (0x043d, 29, 3), // Enhanced Setup Synchronous Connection
    (0x043e, 29, 4), // Enhanced Accept Synchronous Connection
    (0x0445, 32, 1), // Remote OOB Extended Data Request Reply
    (0x0801, 4, 1),  // Hold Mode
    (0x0803, 4, 2),  // Sniff Mode
    (0x0804, 4, 3),  // Exit Sniff Mode
    (0x0807, 4, 6),  // QoS Setup
    (0x0809, 4, 7),  // Role Discovery
    (0x080b, 5, 0),  // Switch Role
    (0x080c, 5, 1),  // Read Link Policy Settings
    (0x080d, 5, 2),  // Write Link Policy Settings
    (0x080e, 5, 3),  // Read Default Link Policy Settings
    (0x080f, 5, 4),  // Write Default Link Policy Settings
    (0x0810, 5, 5),  // Flow Specification
    (0x0811, 17, 4), // Sniff Subrating
    (0x0c01, 5, 6),  // Set Event Mask
    (0x0c05, 6, 0),  // Set Event Filter
    (0x0c08, 6, 1),  // Flush
    (0x0c09, 6, 2),  // Read PIN Type
    (0x0c0a, 6, 3),  // Write PIN Type
    (0x0c0d, 6, 5),  // Read Stored Link Key
    (0x0c11, 6, 6),  // Write Stored Link Key
    (0x0c12, 6, 7),  // Delete Stored Link Key
    (0x0c13, 7, 0),  // Write Local Name
    (0x0c14, 7, 1),  // Read Local Name
    (0x0c15, 7, 2),  // Read Connection Accept Timeout
    (0x0c16, 7, 3),  // Write Connection Accept Timeout
    (0x0c17, 7, 4),  // Read Page Timeout
    (0x0c18, 7, 5),  // Write Page Timeout
    (0x0c19, 7, 6),  // Read Scan Enable
    (0x0c1a, 7, 7),  // Write Scan Enable
    (0x0c1b, 8, 0),  // Read Page Scan Activity
    (0x0c1c, 8, 1),  // Write Page Scan Activity
    (0x0c1d, 8, 2),  // Read Inquiry Scan Activity
    (0x0c1e, 8, 3),  // Write Inquiry Scan Activity
    (0x0c1f, 8, 4),  // Read Authentication Enable
    (0x0c20, 8, 5),  // Write Authentication Enable
    (0x0c23, 9, 0),  // Read Class Of Device
    (0x0c24, 9, 1),  // Write Class Of Device
    (0x0c25, 9, 2),  // Read Voice Setting
    (0x0c26, 9, 3),  // Write Voice Setting
    (0x0c27, 9, 4),  // Read Automatic Flush Timeout
    (0x0c28, 9, 5),  // Write Automatic Flush Timeout
    (0x0c2d, 10, 2), // Read Transmit Power Level
    (0x0c2e, 10, 3), // Read Synchronous Flow Control Enable
    (0x0c2f, 10, 4), // Write Synchronous Flow Control Enable
    (0x0c36, 11, 0), // Read Link Supervision Timeout
    (0x0c37, 11, 1), // Write Link Supervision Timeout
    (0x0c39, 11, 3), // Read Current IAC LAP
    (0x0c3a, 11, 4), // Write Current IAC LAP
    (0x0c3f, 12, 1), // Set AFH Host Channel Classification
    (0x0c42, 12, 4), // Read Inquiry Scan Type
    (0x0c43, 12, 5), // Write Inquiry Scan Type
    (0x0c44, 12, 6), // Read Inquiry Mode
    (0x0c45, 12, 7), // Write Inquiry Mode
    (0x0c46, 13, 0), // Read Page Scan Type
    (0x0c47, 13, 1), // Write Page Scan Type
    (0x0c48, 13, 2), // Read AFH Channel Assessment Mode
    (0x0c49, 13, 3), // Write AFH Channel Assessment Mode
    (0x0c51, 17, 0), // Read Extended Inquiry Response
    (0x0c52, 17, 1), // Write Extended Inquiry Response
    (0x0c53, 17, 2), // Refresh Encryption Key
    (0x0c55, 17, 5), // Read Simple Pairing Mode
    (0x0c56, 17, 6), // Write Simple Pairing Mode
    (0x0c58, 18, 0), // Read Inquiry Response Transmit Power Level
    (0x0c5a, 18, 2), // Read Default Erroneous Data Reporting
    (0x0c5b, 18, 3), // Write Default Erroneous Data Reporting
    (0x0c5f, 19, 6), // Enhanced Flush
    (0x0c60, 20, 2), // Send Keypress Notification
    (0x0c63, 22, 2), // Set Event Mask Page 2
    (0x0c79, 32, 2), // Read Secure Connections Host Support
    (0x0c7a, 32, 3), // Write Secure Connections Host Support
    (0x100b, 29, 5), // Read Local Supported Codecs [v1]
    (0x1401, 15, 2), // Read Failed Contact Counter
    (0x1402, 15, 3), // Reset Failed Contact Counter
    (0x1403, 15, 4), // Read Link Quality
    (0x1405, 15, 5), // Read RSSI
    (0x1406, 15, 6), // Read AFH Channel Map
    (0x1407, 15, 7), // Read Clock
    (0x1408, 20, 4), // Read Encryption Key Size
];

/// The octet and the bit's mask of `opcode` in Read Local Supported Commands, where it is known.
pub fn position(opcode: u16) -> Option<(usize, u8)> {
    if let Some(&(_, octet, mask)) = SINGLE.iter().find(|(op, ..)| *op == opcode) {
        return Some((octet, mask));
    }
    if let Some(&(_, octet, bit)) = SPEC.iter().find(|(op, ..)| *op == opcode) {
        return Some((octet, 1u8.checked_shl(u32::from(bit))?));
    }
    let bit = [RUN_1, RUN_2].into_iter().find_map(|(first, last, at)| {
        if !(first..=last).contains(&opcode) {
            return None;
        }
        at.checked_add(usize::from(opcode.checked_sub(first)?))
    })?;
    let shift = u32::try_from(bit & 7).ok()?;
    Some((bit.wrapping_shr(3), 1u8.checked_shl(shift)?))
}

/// Whether `commands` (Read Local Supported Commands' octets) has `opcode`'s bit; false where its
/// position is not known.
pub fn has(commands: &[u8; 64], opcode: u16) -> bool {
    position(opcode)
        .and_then(|(octet, mask)| commands.get(octet).map(|o| o & mask != 0))
        .unwrap_or(false)
}

/// Clears `opcode`'s bit in `commands`, where its position is known.
pub fn clear(commands: &mut [u8; 64], opcode: u16) {
    if let Some((octet, mask)) = position(opcode)
        && let Some(o) = commands.get_mut(octet)
    {
        *o &= !mask;
    }
}

/// Sets `opcode`'s bit in `commands`, where its position is known.
pub fn set(commands: &mut [u8; 64], opcode: u16) {
    if let Some((octet, mask)) = position(opcode)
        && let Some(o) = commands.get_mut(octet)
    {
        *o |= mask;
    }
}

#[cfg(test)]
mod tests {
    use super::{SPEC, position};
    use reims_vgpu_wireless::bluetooth::commands::KNOWN;

    /// Every position the Linux host stack tests, read from its source, is where this module
    /// puts it.
    #[test]
    fn positions_match_the_ones_the_host_stack_tests() {
        let tested: &[(u16, usize, u8)] = &[
            (0x0406, 0, 0x20),
            (0x041d, 2, 0x80),
            // enhanced_sync_conn_capable (include/net/bluetooth/hci_core.h:2010-2012).
            (0x043d, 29, 0x08),
            (0x0c0d, 6, 0x20),
            (0x0c12, 6, 0x80),
            (0x0c25, 9, 0x04),
            (0x0c46, 13, 0x01),
            (0x0c5a, 18, 0x04),
            (0x0c5b, 18, 0x08),
            (0x1408, 20, 0x10),
            (0x2007, 25, 0x40),
            (0x200c, 26, 0x08),
            (0x200d, 26, 0x10),
            (0x200f, 26, 0x40),
            (0x2010, 26, 0x80),
            (0x2013, 27, 0x04),
            (0x2016, 27, 0x20),
            (0x2025, 34, 0x02),
            (0x2026, 34, 0x04),
            (0x2029, 34, 0x20),
            (0x202a, 34, 0x40),
            (0x202e, 35, 0x04),
            (0x2041, 37, 0x20),
            (0x2042, 37, 0x40),
            (0x2043, 37, 0x80),
            (0x204b, 38, 0x80),
            (0x204e, 39, 0x04),
        ];
        for &(op, octet, mask) in tested {
            assert_eq!(position(op), Some((octet, mask)), "{op:#06x}");
        }
    }

    /// Each row of the specification's table bits.rs uses (Bluetooth Core Specification v5.4,
    /// volume 4, part E, 6.27) is where this module puts it, the stack-tested ones among them:
    /// its octet and bit, as the table gives them.
    #[test]
    fn positions_match_the_specifications_table() {
        let rows: &[(u16, usize, u8)] = &[
            (0x0401, 0, 0),  // Inquiry
            (0x0402, 0, 1),  // Inquiry Cancel
            (0x0403, 0, 2),  // Periodic Inquiry Mode
            (0x0404, 0, 3),  // Exit Periodic Inquiry Mode
            (0x0405, 0, 4),  // Create Connection
            (0x0406, 0, 5),  // Disconnect
            (0x0408, 0, 7),  // Create Connection Cancel
            (0x0409, 1, 0),  // Accept Connection Request
            (0x040a, 1, 1),  // Reject Connection Request
            (0x040b, 1, 2),  // Link Key Request Reply
            (0x040c, 1, 3),  // Link Key Request Negative Reply
            (0x040d, 1, 4),  // PIN Code Request Reply
            (0x040e, 1, 5),  // PIN Code Request Negative Reply
            (0x040f, 1, 6),  // Change Connection Packet Type
            (0x0411, 1, 7),  // Authentication Requested
            (0x0413, 2, 0),  // Set Connection Encryption
            (0x0415, 2, 1),  // Change Connection Link Key
            (0x0419, 2, 3),  // Remote Name Request
            (0x041a, 2, 4),  // Remote Name Request Cancel
            (0x041b, 2, 5),  // Read Remote Supported Features
            (0x041c, 2, 6),  // Read Remote Extended Features
            (0x041d, 2, 7),  // Read Remote Version Information
            (0x041f, 3, 0),  // Read Clock Offset
            (0x0428, 16, 3), // Setup Synchronous Connection
            (0x0429, 16, 4), // Accept Synchronous Connection Request
            (0x042a, 16, 5), // Reject Synchronous Connection Request
            (0x042b, 18, 7), // IO Capability Request Reply
            (0x042c, 19, 0), // User Confirmation Request Reply
            (0x042d, 19, 1), // User Confirmation Request Negative Reply
            (0x042e, 19, 2), // User Passkey Request Reply
            (0x042f, 19, 3), // User Passkey Request Negative Reply
            (0x0430, 19, 4), // Remote OOB Data Request Reply
            (0x0433, 19, 7), // Remote OOB Data Request Negative Reply
            (0x0434, 20, 3), // IO Capability Request Negative Reply
            (0x043d, 29, 3), // Enhanced Setup Synchronous Connection
            (0x043e, 29, 4), // Enhanced Accept Synchronous Connection
            (0x0445, 32, 1), // Remote OOB Extended Data Request Reply
            (0x0801, 4, 1),  // Hold Mode
            (0x0803, 4, 2),  // Sniff Mode
            (0x0804, 4, 3),  // Exit Sniff Mode
            (0x0807, 4, 6),  // QoS Setup
            (0x0809, 4, 7),  // Role Discovery
            (0x080b, 5, 0),  // Switch Role
            (0x080c, 5, 1),  // Read Link Policy Settings
            (0x080d, 5, 2),  // Write Link Policy Settings
            (0x080e, 5, 3),  // Read Default Link Policy Settings
            (0x080f, 5, 4),  // Write Default Link Policy Settings
            (0x0810, 5, 5),  // Flow Specification
            (0x0811, 17, 4), // Sniff Subrating
            (0x0c01, 5, 6),  // Set Event Mask
            (0x0c05, 6, 0),  // Set Event Filter
            (0x0c08, 6, 1),  // Flush
            (0x0c09, 6, 2),  // Read PIN Type
            (0x0c0a, 6, 3),  // Write PIN Type
            (0x0c0d, 6, 5),  // Read Stored Link Key
            (0x0c11, 6, 6),  // Write Stored Link Key
            (0x0c12, 6, 7),  // Delete Stored Link Key
            (0x0c13, 7, 0),  // Write Local Name
            (0x0c14, 7, 1),  // Read Local Name
            (0x0c15, 7, 2),  // Read Connection Accept Timeout
            (0x0c16, 7, 3),  // Write Connection Accept Timeout
            (0x0c17, 7, 4),  // Read Page Timeout
            (0x0c18, 7, 5),  // Write Page Timeout
            (0x0c19, 7, 6),  // Read Scan Enable
            (0x0c1a, 7, 7),  // Write Scan Enable
            (0x0c1b, 8, 0),  // Read Page Scan Activity
            (0x0c1c, 8, 1),  // Write Page Scan Activity
            (0x0c1d, 8, 2),  // Read Inquiry Scan Activity
            (0x0c1e, 8, 3),  // Write Inquiry Scan Activity
            (0x0c1f, 8, 4),  // Read Authentication Enable
            (0x0c20, 8, 5),  // Write Authentication Enable
            (0x0c23, 9, 0),  // Read Class Of Device
            (0x0c24, 9, 1),  // Write Class Of Device
            (0x0c25, 9, 2),  // Read Voice Setting
            (0x0c26, 9, 3),  // Write Voice Setting
            (0x0c27, 9, 4),  // Read Automatic Flush Timeout
            (0x0c28, 9, 5),  // Write Automatic Flush Timeout
            (0x0c2d, 10, 2), // Read Transmit Power Level
            (0x0c2e, 10, 3), // Read Synchronous Flow Control Enable
            (0x0c2f, 10, 4), // Write Synchronous Flow Control Enable
            (0x0c36, 11, 0), // Read Link Supervision Timeout
            (0x0c37, 11, 1), // Write Link Supervision Timeout
            (0x0c39, 11, 3), // Read Current IAC LAP
            (0x0c3a, 11, 4), // Write Current IAC LAP
            (0x0c3f, 12, 1), // Set AFH Host Channel Classification
            (0x0c42, 12, 4), // Read Inquiry Scan Type
            (0x0c43, 12, 5), // Write Inquiry Scan Type
            (0x0c44, 12, 6), // Read Inquiry Mode
            (0x0c45, 12, 7), // Write Inquiry Mode
            (0x0c46, 13, 0), // Read Page Scan Type
            (0x0c47, 13, 1), // Write Page Scan Type
            (0x0c48, 13, 2), // Read AFH Channel Assessment Mode
            (0x0c49, 13, 3), // Write AFH Channel Assessment Mode
            (0x0c51, 17, 0), // Read Extended Inquiry Response
            (0x0c52, 17, 1), // Write Extended Inquiry Response
            (0x0c53, 17, 2), // Refresh Encryption Key
            (0x0c55, 17, 5), // Read Simple Pairing Mode
            (0x0c56, 17, 6), // Write Simple Pairing Mode
            (0x0c58, 18, 0), // Read Inquiry Response Transmit Power Level
            (0x0c5a, 18, 2), // Read Default Erroneous Data Reporting
            (0x0c5b, 18, 3), // Write Default Erroneous Data Reporting
            (0x0c5f, 19, 6), // Enhanced Flush
            (0x0c60, 20, 2), // Send Keypress Notification
            (0x0c63, 22, 2), // Set Event Mask Page 2
            (0x0c79, 32, 2), // Read Secure Connections Host Support
            (0x0c7a, 32, 3), // Write Secure Connections Host Support
            (0x100b, 29, 5), // Read Local Supported Codecs [v1]
            (0x1401, 15, 2), // Read Failed Contact Counter
            (0x1402, 15, 3), // Reset Failed Contact Counter
            (0x1403, 15, 4), // Read Link Quality
            (0x1405, 15, 5), // Read RSSI
            (0x1406, 15, 6), // Read AFH Channel Map
            (0x1407, 15, 7), // Read Clock
            (0x1408, 20, 4), // Read Encryption Key Size
        ];
        assert_eq!(rows.len(), SPEC.len());
        for &(op, octet, bit) in rows {
            assert_eq!(position(op), Some((octet, 1 << bit)), "{op:#06x}");
        }
    }

    /// The guest's controller model tells the bits of the commands it answers itself: each is
    /// where this module puts it, where it puts one.
    #[test]
    fn the_models_positions_agree() {
        let mut both = 0;
        for k in KNOWN {
            let (Some(bit), Some(at)) = (k.bit, position(k.opcode)) else {
                continue;
            };
            let want = (usize::from(bit / 8), 1u8 << (bit % 8));
            assert_eq!(at, want, "{:#06x}", k.opcode);
            both += 1;
        }
        assert!(both >= 50, "{both}");
    }

    /// Outside the runs, the single commands and the specification's rows, no position is
    /// guessed.
    #[test]
    fn unknown_positions_are_none() {
        for op in [0x0c03_u16, 0x0c21, 0x0c22, 0x0c7c, 0x1001, 0x204f, 0xfc01] {
            assert_eq!(position(op), None, "{op:#06x}");
        }
    }
}
