//! What the arbiter learned of R at its init ([`crate::init`]), and what it tells each stack of
//! it.
//!
//! The arbiter answers the stacks' reads of R's identity and capabilities itself, from these
//! claims, without a trip to R: both stacks see R's features and buffers, the host its address
//! too. What it tells each stack R can do is R's own answer less what that stack may not send:
//! - neither stack is told of the stored link keys' commands, which the arbiter never sends R
//!   ([`crate::classify`]);
//! - neither is told of a command R claims and then fails at the arbiter's init, which is how
//!   the arbiter learns, from R's own answers, what the kernel's driver keeps from a chip by a
//!   quirk;
//! - neither is told of Enhanced Setup Synchronous Connection unless R's company, as R's own
//!   version answer names it, has a row in the one table of company rules ([`COMPANIES`]) that
//!   keeps it;
//! - neither is told of transparent SCO where R's USB alternate settings lack wideband speech's
//!   ([`crate::drv::narrowband`]);
//! - the guest is told only of the commands it may send: the reads answered here, its share of
//!   LE state, BR/EDR's settings that it keeps in a view of its own, its classic links' creates,
//!   accepts and pairing replies, its inquiries and remote name requests, its synchronous
//!   links' setups and accepts where it has a share of R's SCO buffers, and the commands on a
//!   link of its own; and only of the features whose commands it is told, LE's
//!   (`GUEST_LE_FEATURES`) and BR/EDR's (`GUEST_LMP_FEATURES`). LE Extended Advertising it is
//!   told of only where its model named it as a guest that uses it ([`Claims::uses_sets`]).
//!
//! Everything here has a fixed size: three feature pages and the specification's 64 octets of
//! supported commands.

use crate::arbiter::Stack;
use crate::bits;
use crate::buffers::{Share, Shares};
use crate::hci::{self, Command, u8_at, u16_at};

/// The LMP feature pages the arbiter reads and keeps: page 0 and the extended pages 1 and 2, as
/// many as the Linux host stack keeps (HCI_MAX_PAGES). A controller that names a higher page has
/// 2 told as its highest.
pub const PAGES: usize = 3;

/// The longest LE packet the guest is told of an R whose LE names none of its own: the most one
/// packet on the air carries.
const LE_LONGEST: u16 = 251;

/// Invalid HCI Command Parameters, the answer to a feature page past the highest.
const INVALID_PARAMETERS: u8 = 0x12;

/// The stored link keys' read, write and delete: the arbiter never sends them R (R keeps no key
/// of either stack's) and tells neither stack of them, so neither stack's init sends one.
pub const STORED_KEYS: [u16; 3] = [0x0c0d, 0x0c11, 0x0c12];

/// The commands an unbranded clone of a CSR controller locks up on, which the kernel's driver
/// keeps from one by its quirks (btusb.c, the fake-CSR quirks): Read Voice Setting, Read Page
/// Scan Type, and the default erroneous data reporting's read and write.
pub const CLONE_LOCKS: [u16; 4] = [0x0c25, 0x0c46, 0x0c5a, 0x0c5b];

/// Enhanced Setup Synchronous Connection, which the host's stack sends for a SCO link where R
/// has it (enhanced_sync_conn_capable, include/net/bluetooth/hci_core.h:2010-2012), and the
/// plain Setup Synchronous Connection where it does not.
pub const ENHANCED_SETUP: u16 = 0x043d;

/// Transparent Synchronous Data, the LMP feature (page 0, octet 2, bit 3: LMP_TRANSPARENT,
/// include/net/bluetooth/hci.h:589) without which the host's stack refuses wideband speech
/// (net/bluetooth/sco.c:344).
const TRANSPARENT: u8 = 0x08;

/// A company's row in the table of company rules: what the kernel's driver does for that
/// company's chips that the stacks are to be told.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Company {
    /// The company identifier, as R's version answer names it (Read Local Version
    /// Information's Company_Identifier, the Bluetooth SIG's assigned number).
    pub id: u16,
    /// The company's name.
    pub name: &'static str,
    /// Whether the stacks are told of Enhanced Setup Synchronous Connection where R has it.
    pub enhanced_setup: bool,
    /// The kernel's rule this row follows (Linux v7.2, drivers/bluetooth/btusb.c).
    pub source: &'static str,
    /// Whether the match of the company to the chips the kernel's rule is for is inferred: the
    /// kernel keys its rule on the chip's USB ids, not on the company it answers. A row stays
    /// inferred until tier 2 or a real adapter shows it.
    pub inferred: bool,
}

/// The one table of company rules, keyed by the company R's own version answer names (a
/// controller's standard answer over the protocol, the key the kernel's own drivers set: btusb.c
/// gives MediaTek's chips manufacturer 70, btusb.c:4265). A row that keeps the command passes R's
/// own bit through, as the host's stack uses it without the arbiter: its evidence is that the
/// kernel's drivers for the company's chips set no quirk on it. A company with no row gets the
/// conservative claims, never a guess: no Enhanced Setup Synchronous Connection, so the host's
/// stack sets its SCO links up with the plain command, as the kernel does under
/// HCI_QUIRK_BROKEN_ENHANCED_SETUP_SYNC_CONN.
pub static COMPANIES: [Company; 6] = [
    Company {
        id: 70,
        name: "MediaTek",
        enhanced_setup: false,
        source: "btusb.c:4269: HCI_QUIRK_BROKEN_ENHANCED_SETUP_SYNC_CONN for BTUSB_MEDIATEK",
        inferred: true,
    },
    Company {
        id: 29,
        name: "Qualcomm",
        enhanced_setup: false,
        source: "btusb.c:3714-3717: HCI_QUIRK_BROKEN_ENHANCED_SETUP_SYNC_CONN in \
                 btusb_setup_qca, \"doesn't seem to work with the likes of HSP/HFP mSBC\"",
        inferred: true,
    },
    Company {
        id: 69,
        name: "Qualcomm Atheros",
        enhanced_setup: false,
        source: "btusb.c:3714-3717: HCI_QUIRK_BROKEN_ENHANCED_SETUP_SYNC_CONN in \
                 btusb_setup_qca, \"doesn't seem to work with the likes of HSP/HFP mSBC\"",
        inferred: true,
    },
    Company {
        id: 93,
        name: "Realtek",
        enhanced_setup: true,
        source: "btusb.c:4328-4338: BTUSB_REALTEK sets no quirk on the enhanced setup; its \
                 wideband rule is an alternate setting's, BTUSB_USE_ALT3_FOR_WBS",
        inferred: true,
    },
    Company {
        id: 2,
        name: "Intel",
        enhanced_setup: true,
        source: "btintel.c:3757, btintel_pcie.c:2815, btusb.c:4284: Intel's setups give \
                 manufacturer 2 and set no quirk on the enhanced setup (set only at btusb.c:3717 \
                 and 4269)",
        inferred: true,
    },
    Company {
        id: 15,
        name: "Broadcom",
        enhanced_setup: true,
        source: "btusb.c:4217-4233: the patchram and Apple setups give manufacturer 15 and set \
                 no quirk on the enhanced setup (set only at btusb.c:3717 and 4269)",
        inferred: true,
    },
];

/// The row of `id` in the table of company rules, where it has one.
pub fn company(id: u16) -> Option<&'static Company> {
    COMPANIES.iter().find(|c| c.id == id)
}

/// The reads the arbiter answers either stack from its claims. R's address is the guest's too:
/// its links, BR/EDR's and LE's, go on the air under it, and the guest's own host makes an LE
/// pairing's check values from it.
const READS: [u16; 12] = [
    0x1001, // Read Local Version Information
    0x1002, // Read Local Supported Commands
    0x1003, // Read Local Supported Features
    0x1004, // Read Local Extended Features
    0x1005, // Read Buffer Size
    0x1009, // Read BD_ADDR
    0x2002, // LE Read Buffer Size
    0x2003, // LE Read Local Supported Features
    0x200f, // LE Read Filter Accept List Size
    0x202a, // LE Read Resolving List Size
    0x203a, // LE Read Maximum Advertising Data Length
    0x203b, // LE Read Number of Supported Advertising Sets
];

/// The commands the guest is told R has, where R has them and their bits are known
/// ([`bits`]): the reads answered here, its LE event mask and random address, its connections'
/// creation, scanning, its entries in the filter accept list and the resolving list with
/// address resolution, the reads and sums that change nothing in R, and the commands on a link
/// of its own. The arbiter takes more from the guest than these, those of the LE features it is
/// not told of ([`GUEST_LE_FEATURES`]) among them. A macOS guest leaves its adapter off where LE
/// Read Supported States is not among them (measured on macOS 26.7.2). Each later share of LE
/// state with the guest adds its commands here.
const GUEST_COMMANDS: [u16; 35] = [
    0x2001, // LE Set Event Mask
    0x2005, // LE Set Random Address
    0x200d, // LE Create Connection
    0x200e, // LE Create Connection Cancel
    0x200b, // LE Set Scan Parameters
    0x200c, // LE Set Scan Enable
    0x2010, // LE Clear Filter Accept List
    0x2011, // LE Add Device To Filter Accept List
    0x2012, // LE Remove Device From Filter Accept List
    0x2027, // LE Add Device To Resolving List
    0x2028, // LE Remove Device From Resolving List
    0x2029, // LE Clear Resolving List
    0x202b, // LE Read Peer Resolvable Address
    0x202c, // LE Read Local Resolvable Address
    0x202d, // LE Set Address Resolution Enable
    0x204e, // LE Set Privacy Mode
    0x2002, // LE Read Buffer Size
    0x2003, // LE Read Local Supported Features
    0x200f, // LE Read Filter Accept List Size
    0x202a, // LE Read Resolving List Size
    0x2017, // LE Encrypt
    0x2018, // LE Rand
    0x201c, // LE Read Supported States
    0x204b, // LE Read Transmit Power
    0x0406, // Disconnect
    0x041d, // Read Remote Version Information
    0x0c2d, // Read Transmit Power Level
    0x1405, // Read RSSI
    0x1408, // Read Encryption Key Size
    0x2013, // LE Connection Update
    0x2015, // LE Read Channel Map
    0x2016, // LE Read Remote Features
    0x2019, // LE Enable Encryption
    0x201a, // LE Long Term Key Request Reply
    0x201b, // LE Long Term Key Request Negative Reply
];

/// BR/EDR's settings the guest writes and reads in a view of its own, which the arbiter answers
/// and makes R's single value from (`arbiter/bredr_state.rs`): each setting's write and read,
/// and Set Event Filter, whose clearing of every filter it keeps. The guest is told of those
/// whose bits are known ([`bits`]), where R has them: every one but Read and Write Encryption
/// Mode, whose bits the specification no longer has.
pub(crate) const GUEST_BREDR: [u16; 48] = [
    0x0c01, // Set Event Mask
    0x0c63, // Set Event Mask Page 2
    0x0c3a, // Write Current IAC LAP
    0x0c39, // Read Current IAC LAP
    0x0c47, // Write Page Scan Type
    0x0c46, // Read Page Scan Type
    0x0c43, // Write Inquiry Scan Type
    0x0c42, // Read Inquiry Scan Type
    0x0c1c, // Write Page Scan Activity
    0x0c1b, // Read Page Scan Activity
    0x0c1e, // Write Inquiry Scan Activity
    0x0c1d, // Read Inquiry Scan Activity
    0x0c24, // Write Class of Device
    0x0c23, // Read Class of Device
    0x0c13, // Write Local Name
    0x0c14, // Read Local Name
    0x0c52, // Write Extended Inquiry Response
    0x0c51, // Read Extended Inquiry Response
    0x0c1a, // Write Scan Enable
    0x0c19, // Read Scan Enable
    0x080f, // Write Default Link Policy Settings
    0x080e, // Read Default Link Policy Settings
    0x0c26, // Write Voice Setting
    0x0c25, // Read Voice Setting
    0x0c5b, // Write Default Erroneous Data Reporting
    0x0c5a, // Read Default Erroneous Data Reporting
    0x0c45, // Write Inquiry Mode
    0x0c44, // Read Inquiry Mode
    0x0c18, // Write Page Timeout
    0x0c17, // Read Page Timeout
    0x0c16, // Write Connection Accept Timeout
    0x0c15, // Read Connection Accept Timeout
    0x0c56, // Write Simple Pairing Mode
    0x0c55, // Read Simple Pairing Mode
    0x0c7a, // Write Secure Connections Host Support
    0x0c79, // Read Secure Connections Host Support
    0x0c20, // Write Authentication Enable
    0x0c1f, // Read Authentication Enable
    0x0c0a, // Write PIN Type
    0x0c09, // Read PIN Type
    0x0c22, // Write Encryption Mode
    0x0c21, // Read Encryption Mode
    0x0c49, // Write AFH Channel Assessment Mode
    0x0c48, // Read AFH Channel Assessment Mode
    0x0c3f, // Set AFH Host Channel Classification
    0x0c2f, // Write Synchronous Flow Control Enable
    0x0c2e, // Read Synchronous Flow Control Enable
    0x0c05, // Set Event Filter
];

/// BR/EDR's commands of the guest's classic links (`arbiter/classic.rs`): its creates toward a
/// peer and their cancels, its answers to the connection requests offered to it, the pairing
/// replies for a peer its link or pending link is to, and the commands on a link of its own.
/// The guest is told of those whose bits are known ([`bits`]), where R has them: every one but
/// Park State and Exit Park State, whose bits the specification no longer has.
pub(crate) const GUEST_CLASSIC: [u16; 49] = [
    0x0405, // Create Connection
    0x0408, // Create Connection Cancel
    0x0409, // Accept Connection Request
    0x040a, // Reject Connection Request
    0x040b, // Link Key Request Reply
    0x040c, // Link Key Request Negative Reply
    0x040d, // PIN Code Request Reply
    0x040e, // PIN Code Request Negative Reply
    0x040f, // Change Connection Packet Type
    0x0411, // Authentication Requested
    0x0413, // Set Connection Encryption
    0x0415, // Change Connection Link Key
    0x041b, // Read Remote Supported Features
    0x041c, // Read Remote Extended Features
    0x041f, // Read Clock Offset
    0x042b, // IO Capability Request Reply
    0x042c, // User Confirmation Request Reply
    0x042d, // User Confirmation Request Negative Reply
    0x042e, // User Passkey Request Reply
    0x042f, // User Passkey Request Negative Reply
    0x0430, // Remote OOB Data Request Reply
    0x0433, // Remote OOB Data Request Negative Reply
    0x0434, // IO Capability Request Negative Reply
    0x0445, // Remote OOB Extended Data Request Reply
    0x0801, // Hold Mode
    0x0803, // Sniff Mode
    0x0804, // Exit Sniff Mode
    0x0805, // Park State
    0x0806, // Exit Park State
    0x0807, // QoS Setup
    0x0809, // Role Discovery
    0x080b, // Switch Role
    0x080c, // Read Link Policy Settings
    0x080d, // Write Link Policy Settings
    0x0810, // Flow Specification
    0x0811, // Sniff Subrating
    0x0c08, // Flush
    0x0c27, // Read Automatic Flush Timeout
    0x0c28, // Write Automatic Flush Timeout
    0x0c36, // Read Link Supervision Timeout
    0x0c37, // Write Link Supervision Timeout
    0x0c53, // Refresh Encryption Key
    0x0c5f, // Enhanced Flush
    0x0c60, // Send Keypress Notification
    0x1401, // Read Failed Contact Counter
    0x1402, // Reset Failed Contact Counter
    0x1403, // Read Link Quality
    0x1406, // Read AFH Channel Map
    0x1407, // Read Clock
];

/// BR/EDR's inquiry and remote name commands, which the arbiter carries for both stacks
/// (`arbiter/inquiry.rs`), and Read Inquiry Response Transmit Power Level, a read of R's own
/// value. Every one's bit is known.
pub(crate) const GUEST_INQUIRY: [u16; 7] = [
    0x0401, // Inquiry
    0x0402, // Inquiry Cancel
    0x0403, // Periodic Inquiry Mode
    0x0404, // Exit Periodic Inquiry Mode
    0x0419, // Remote Name Request
    0x041a, // Remote Name Request Cancel
    0x0c58, // Read Inquiry Response Transmit Power Level
];

/// BR/EDR's synchronous link commands, which the arbiter carries for the guest on its own ACL
/// links (`arbiter/sco.rs`): told where the guest has a share of R's SCO buffers. Every one's
/// bit is known.
pub(crate) const GUEST_SCO: [u16; 5] = [
    0x0428, // Setup Synchronous Connection
    0x0429, // Accept Synchronous Connection Request
    0x042a, // Reject Synchronous Connection Request
    0x043d, // Enhanced Setup Synchronous Connection
    0x043e, // Enhanced Accept Synchronous Connection Request
];

/// The advertising commands the guest is told R has where it shares R's advertising sets: legacy
/// advertising's, which the arbiter carries on a set of the guest's. A guest that uses the sets
/// itself is told [`EXTENDED`] too; the arbiter takes those from any guest all the same.
const GUEST_ADVERTISING: [u16; 4] = [0x2006, 0x2008, 0x2009, 0x200a];

/// The commands of LE Extended Advertising ([`GUEST_LE_FEATURES`]), its scan and its connections
/// among them, which a guest is told all together with the feature or not at all
/// ([`Claims::guest_sets`]).
const EXTENDED: [u16; 12] = [
    0x2035, 0x2036, 0x2037, 0x2038, 0x2039, 0x203a, 0x203b, 0x203c, 0x203d, 0x2041, 0x2042, 0x2043,
];

/// The LE features the guest is told where R has them, each by its bit (volume 6, part B, 4.6)
/// with the commands it is told with: it is told a feature only where it is told every one of
/// them, and no other feature at all. A stack goes by the features to choose its commands, and
/// macOS leaves the adapter off where one it chose so is not named: it reads the LE buffers with
/// `LE Read Buffer Size [v2]` where the isochronous channels are there, which the guest has not.
///
/// None is here whose events a macOS guest does not ask for: its LE event mask is that of
/// Bluetooth 4.0, the subevents 1 to 5 (measured on macOS 11.7.11 to 26.7.2), and it goes by the
/// features all the same. A link has states that wait for the data length and for the PHY (read
/// from their names), by LE Data Length Change and LE PHY Update Complete, for the data packet
/// length extension (bit 5) and the 2M and Coded PHYs (bits 8 and 11). macOS 26.7.2 sent nothing
/// more on a link once it had the features, both ends having the length extension (measured; the
/// guest was told an LE pool of no packets then too, so which of the two held it is not known).
/// The others left out are the connection parameters request (bit 1, LE Remote Connection Parameter
/// Request), the extended scanning filter policies (bit 7, LE Directed Advertising Report) and
/// channel selection algorithm #2 (bit 14, LE Channel Selection Algorithm). Extended advertising's
/// reports and ends (bit 12) go to a guest that uses it whatever its mask. Link-layer privacy stays:
/// a connection's completion comes in the form the mask asks for ([`crate::conn::for_mask`]). The
/// guest's links are so at 1M, 27 bytes a packet on the air, as an adapter of Bluetooth 4.0 has
/// them.
const GUEST_LE_FEATURES: [(u8, &[u16]); 10] = [
    (0, &[0x2019, 0x201a, 0x201b]), // LE Encryption
    (2, &[]),                       // Extended Reject Indication
    (3, &[0x2016]),                 // Peripheral-initiated Features Exchange
    // LL Privacy. The timeout of R's own resolvable addresses (0x202e) is the arbiter's alone.
    (6, &[0x2027, 0x2028, 0x2029, 0x202a, 0x202d, 0x204e]),
    (9, &[]),  // Stable Modulation Index, transmitter
    (10, &[]), // Stable Modulation Index, receiver
    // LE Extended Advertising, of a guest that uses it alone. macOS 26 does with a boot argument;
    // without the feature it then neither advertises nor scans (measured on macOS 26.7.2).
    (12, &EXTENDED),
    (15, &[]), // LE Power Class 1
    (16, &[]), // Minimum Number of Used Channels Procedure
    (27, &[]), // Remote Public Key Validation
];

/// The commands of a synchronous link, which the guest is told together where it may have one.
const SCO: &[u16] = &[0x0428, 0x0429, 0x042a];

/// The link manager's features the guest is told where R has them, each by its page and its bit
/// (volume 2, part C, 3.3), with the commands it is told with, as [`GUEST_LE_FEATURES`] has LE's.
/// Page 1 is a stack's own settings, not R's, and is not here: the guest's model answers it.
/// What is not here, the guest is not told:
/// - park state, which the specification no longer has;
/// - the variable inquiry transmit power and the enhanced power control, whose commands (0x0c59,
///   0x0c68) the arbiter does not carry for the guest;
/// - page 2's connectionless peripheral broadcast and its synchronization train, its slot
///   availability and its ping, whose commands the guest is not told either.
///
/// Simple pairing brings one more command, the read of R's out-of-band data (0x0c57), which the
/// arbiter refuses the guest: a pairing without that data needs none of it.
const GUEST_LMP_FEATURES: [(usize, u8, &[u16]); 54] = [
    (0, 0, &[]),                // 3-slot packets
    (0, 1, &[]),                // 5-slot packets
    (0, 2, &[0x0413]),          // Encryption
    (0, 3, &[]),                // Slot offset
    (0, 4, &[]),                // Timing accuracy
    (0, 5, &[0x080b]),          // Role switch
    (0, 6, &[0x0801]),          // Hold mode
    (0, 7, &[0x0803, 0x0804]),  // Sniff mode
    (0, 9, &[]),                // Power control requests
    (0, 10, &[]),               // Channel quality driven data rate
    (0, 11, SCO),               // SCO link
    (0, 12, SCO),               // HV2 packets
    (0, 13, SCO),               // HV3 packets
    (0, 14, SCO),               // u-law log synchronous data
    (0, 15, SCO),               // A-law log synchronous data
    (0, 16, SCO),               // CVSD synchronous data
    (0, 17, &[]),               // Paging parameter negotiation
    (0, 18, &[]),               // Power control
    (0, 19, SCO),               // Transparent synchronous data
    (0, 20, &[]),               // Flow control lag, its lowest bit
    (0, 21, &[]),               // Flow control lag, its middle bit
    (0, 22, &[]),               // Flow control lag, its highest bit
    (0, 23, &[]),               // Broadcast encryption
    (0, 25, &[]),               // Enhanced Data Rate ACL 2 Mb/s mode
    (0, 26, &[]),               // Enhanced Data Rate ACL 3 Mb/s mode
    (0, 27, &[]),               // Enhanced inquiry scan
    (0, 28, &[0x0c42, 0x0c43]), // Interlaced inquiry scan
    (0, 29, &[0x0c46, 0x0c47]), // Interlaced page scan
    (0, 30, &[0x0c44, 0x0c45]), // RSSI with inquiry results
    (0, 31, SCO),               // Extended SCO link (EV3 packets)
    (0, 32, SCO),               // EV4 packets
    (0, 33, SCO),               // EV5 packets
    (0, 35, &[]),               // AFH capable peripheral
    (0, 36, &[0x0c48, 0x0c49]), // AFH classification peripheral
    (0, 37, &[]),               // BR/EDR not supported
    (0, 38, &[]),               // LE supported (controller)
    (0, 39, &[]),               // 3-slot Enhanced Data Rate ACL packets
    (0, 40, &[]),               // 5-slot Enhanced Data Rate ACL packets
    (0, 41, &[0x0811]),         // Sniff subrating
    (0, 42, &[0x0c53]),         // Pause encryption
    (0, 43, &[0x0c3f, 0x1406]), // AFH capable central
    (0, 44, &[0x0c48, 0x0c49]), // AFH classification central
    (0, 45, SCO),               // Enhanced Data Rate eSCO 2 Mb/s mode
    (0, 46, SCO),               // Enhanced Data Rate eSCO 3 Mb/s mode
    (0, 47, SCO),               // 3-slot Enhanced Data Rate eSCO packets
    (0, 48, &[0x0c51, 0x0c52]), // Extended inquiry response
    (0, 49, &[]),               // Simultaneous LE and BR/EDR to the same device
    // Secure Simple Pairing (controller)
    (
        0,
        51,
        &[
            0x0c55, 0x0c56, 0x042b, 0x042c, 0x042d, 0x042e, 0x042f, 0x0430, 0x0433, 0x0434,
        ],
    ),
    (0, 52, &[]),                      // Encapsulated PDU
    (0, 53, &[0x0c5a, 0x0c5b]),        // Erroneous data reporting
    (0, 54, &[0x0c5f]),                // Non-flushable packet boundary flag
    (0, 56, &[]),                      // The link supervision timeout's changed event
    (0, 63, &[0x041c]),                // Extended features
    (2, 8, &[0x0c79, 0x0c7a, 0x0445]), // Secure Connections (controller)
];

/// LE Coded's bit (bit 11) in the second octet of the LE features.
const CODED: u8 = 0x08;

/// The most advertising sets a controller has: LE Read Number of Supported Advertising Sets
/// answers at most 0xF0 (volume 4, part E, 7.8.58).
pub const MAX_SETS: u8 = 0xf0;

/// Whether `opcode` is an advertising command: legacy advertising's, and the extended and
/// periodic advertising sets' (volume 4, part E, 7.8.5 to 7.8.9 and 7.8.53 to 7.8.63).
pub fn advertising(opcode: u16) -> bool {
    matches!(opcode, 0x2006..=0x200a | 0x2035..=0x2040)
}

/// Whether R's version answer (Read Local Version Information's return parameters) is an
/// unbranded clone's of a CSR controller, by the kernel's own rule (btusb.c, the fake-CSR
/// check): a controller that says it is CSR's (company 10) and whose HCI revision and LMP
/// subversion, both CSR's firmware build, differ, or whose build predates the Bluetooth version
/// it claims.
pub fn csr_clone(version: &[u8]) -> bool {
    let hci_version = u8_at(version, 0);
    let revision = u16_at(version, 1);
    let company = u16_at(version, 4);
    let build = u16_at(version, 6);
    // The last build of each version: 1.1, 1.2, 2.0, 2.1 and 4.0.
    let lasts: [(u16, u8); 5] = [
        (0x034e, 1),
        (0x0529, 2),
        (0x0c5c, 3),
        (0x1899, 4),
        (0x22bb, 6),
    ];
    company == 10
        && (revision != build
            || lasts
                .iter()
                .any(|&(last, version)| build <= last && hci_version > version))
}

/// `returns` as `N` bytes, zero past its end.
pub(crate) fn take<const N: usize>(returns: &[u8]) -> [u8; N] {
    let mut out = [0; N];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8_at(returns, i);
    }
    out
}

/// What the arbiter learned of R, each field R's answer's return parameters after its status.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Claims {
    /// Read Local Version Information's.
    pub(crate) version: [u8; 8],
    /// Read Local Supported Commands', less the commands the arbiter learned R fails and the
    /// ones it never sends.
    pub(crate) commands: [u8; 64],
    /// The LMP feature pages 0 to 2.
    pub(crate) features: [[u8; 8]; PAGES],
    /// The highest page R answered, at most `PAGES - 1`.
    pub(crate) max_page: u8,
    /// Read BD_ADDR's.
    pub(crate) address: [u8; 6],
    /// Read Buffer Size's.
    pub(crate) buffers: [u8; 7],
    /// LE Read Buffer Size's.
    pub(crate) le_buffers: [u8; 3],
    /// LE Read Local Supported Features'.
    pub(crate) le_features: [u8; 8],
    /// The filter accept list's size, where R gave it.
    pub(crate) accept_list: Option<u8>,
    /// The resolving list's size, where R gave it.
    pub(crate) resolving_list: Option<u8>,
    /// Whether R does no Write Authenticated Payload Timeout: the arbiter then answers a stack's
    /// itself, as the kernel skips it for such a chip (hci_event.c, its quirk).
    pub(crate) answers_payload_timeout: bool,
    /// R's advertising sets, at most [`MAX_SETS`]; 0 without LE extended advertising.
    pub(crate) sets: u8,
    /// LE Read Maximum Advertising Data Length's.
    pub(crate) max_advertising_data: [u8; 2],
    /// Whether R scans with the extended commands: it has LE extended advertising and took LE
    /// Set Extended Scan Parameters at the arbiter's init. Where it failed them, as some chips do
    /// that claim them, the arbiter scans with the legacy commands, which such a chip takes
    /// beside its extended advertising.
    pub(crate) ext_scan: bool,
    /// Whether the guest here now uses advertising sets, as its model said, which is not R's to
    /// say: no other guest is told of LE Extended Advertising.
    pub(crate) uses_sets: bool,
}

impl Default for Claims {
    fn default() -> Claims {
        Claims {
            version: [0; 8],
            commands: [0; 64],
            features: [[0; 8]; PAGES],
            max_page: 0,
            address: [0; 6],
            buffers: [0; 7],
            le_buffers: [0; 3],
            le_features: [0; 8],
            accept_list: None,
            resolving_list: None,
            answers_payload_timeout: false,
            sets: 0,
            max_advertising_data: [0; 2],
            ext_scan: false,
            uses_sets: false,
        }
    }
}

impl Claims {
    /// Whether R has LE (LMP features page 0, LE Supported (Controller)).
    pub fn has_le(&self) -> bool {
        self.feature(0, 4) & 0x40 != 0
    }

    /// Whether R has extended LMP feature pages (page 0, Extended features).
    pub fn extended_features(&self) -> bool {
        self.feature(0, 7) & 0x80 != 0
    }

    /// Whether R has LE Extended Advertising (LE features bit 12), and with it advertising sets
    /// of their own addresses, which the stacks can share; without, R advertises only legacy
    /// advertising's one set under its one random address.
    pub fn extended_advertising(&self) -> bool {
        u8_at(&self.le_features, 1) & 0x10 != 0
    }

    /// Whether the stacks are told R scans on LE Coded (LE features bit 11): R said so, and took
    /// a scan on it at the arbiter's init.
    pub fn coded(&self) -> bool {
        u8_at(&self.le_features, 1) & CODED != 0
    }

    /// Takes LE Coded out of the LE features both stacks are told: R failed a scan on it.
    pub(crate) fn clear_coded(&mut self) {
        if let Some(f) = self.le_features.get_mut(1) {
            *f &= !CODED;
        }
    }

    /// The advertising sets `stack` is told R has, and may hold: on R with LE extended
    /// advertising, one for the host (its stack advertises only when an application asks) and
    /// the rest for the guest; none without.
    pub fn sets_for(&self, stack: Stack) -> u8 {
        if !self.extended_advertising() {
            return 0;
        }
        match stack {
            Stack::Host => self.sets.min(1),
            Stack::Guest => self.sets.saturating_sub(1),
        }
    }

    /// The advertising sets a guest that uses them gets: its share of R's, and none where it is not
    /// told of LE Extended Advertising all the same, as R lacks one of its commands ([`EXTENDED`]).
    pub fn guest_sets(&self) -> u8 {
        if EXTENDED.iter().all(|op| self.has(*op)) {
            self.sets_for(Stack::Guest)
        } else {
            0
        }
    }

    /// Whether R is an unbranded clone of a CSR controller ([`csr_clone`]).
    pub fn csr_clone(&self) -> bool {
        csr_clone(&self.version)
    }

    /// R's company, as its version answer names it.
    pub fn company(&self) -> u16 {
        u16_at(&self.version, 4)
    }

    /// Takes out what R's company's row does not keep, or what a company with no row is not
    /// told ([`COMPANIES`]): Enhanced Setup Synchronous Connection.
    pub(crate) fn company_rules(&mut self) {
        if !company(self.company()).is_some_and(|c| c.enhanced_setup) {
            self.clear(ENHANCED_SETUP);
        }
    }

    /// Whether the stacks are told R has transparent SCO, which wideband speech needs.
    pub fn transparent(&self) -> bool {
        self.feature(0, 2) & TRANSPARENT != 0
    }

    /// Takes transparent SCO out of the features both stacks are told: R's USB alternate
    /// settings lack wideband speech's ([`crate::drv::narrowband`]).
    pub(crate) fn narrowband(&mut self) {
        if let Some(o) = self.features.first_mut().and_then(|p| p.get_mut(2)) {
            *o &= !TRANSPARENT;
        }
    }

    /// R's ACL data buffers as the arbiter splits them between the stacks ([`crate::buffers`]):
    /// its BR/EDR packets, and LE's own where LE Read Buffer Size names a length.
    pub fn shares(&self) -> Shares {
        let le = if u16_at(&self.le_buffers, 0) == 0 {
            0
        } else {
            u16::from(u8_at(&self.le_buffers, 2))
        };
        Shares::split(u16_at(&self.buffers, 3), le)
    }

    /// `stack`'s share of R's SCO packets (Read Buffer Size's count): the guest gets half,
    /// rounded down, where R has two or more, and the host the rest, so that the host always
    /// keeps one where R has one.
    pub fn sco_share(&self, stack: Stack) -> u16 {
        let n = u16_at(&self.buffers, 5);
        let guest = if n >= 2 {
            n.checked_div(2).unwrap_or(0)
        } else {
            0
        };
        match stack {
            Stack::Host => n.saturating_sub(guest),
            Stack::Guest => guest,
        }
    }

    /// Whether the guest may have synchronous links: its share of R's SCO packets is not 0.
    pub fn guest_sco(&self) -> bool {
        self.sco_share(Stack::Guest) > 0
    }

    /// The packets `stack` is told.
    fn told_packets(&self, stack: Stack) -> Share {
        let shares = self.shares();
        match stack {
            Stack::Host => shares.host,
            Stack::Guest => shares.guest_told(),
        }
    }

    /// Read Buffer Size's return parameters for `stack`: R's, but for the ACL and SCO packets,
    /// which are `stack`'s shares of R's BR/EDR pool and of its SCO packets.
    fn buffers_for(&self, stack: Stack) -> [u8; 7] {
        let mut out = self.buffers;
        let [lo, hi] = self.told_packets(stack).acl.to_le_bytes();
        let [sco_lo, sco_hi] = self.sco_share(stack).to_le_bytes();
        for (at, byte) in [(3, lo), (4, hi), (5, sco_lo), (6, sco_hi)] {
            if let Some(o) = out.get_mut(at) {
                *o = byte;
            }
        }
        out
    }

    /// LE Read Buffer Size's return parameters for `stack`: R's, but for the packets of LE's own
    /// pool, which are `stack`'s share. Where LE shares the BR/EDR pool, the host is told R's 0,
    /// and the guest its LE packets of that pool, as long as R's LE ones where R names a length,
    /// and else as BR/EDR's, at most [`LE_LONGEST`].
    fn le_buffers_for(&self, stack: Stack) -> [u8; 3] {
        let own = self.shares().own_le;
        if !self.has_le() || (stack == Stack::Host && !own) {
            return self.le_buffers;
        }
        let mut len = u16_at(&self.le_buffers, 0);
        if len == 0 {
            len = u16_at(&self.buffers, 0).min(LE_LONGEST);
        }
        let [lo, hi] = len.to_le_bytes();
        let packets = self.told_packets(stack).le;
        [lo, hi, u8::try_from(packets).unwrap_or(u8::MAX)]
    }

    /// Whether R has `opcode`, as the arbiter now knows: R said so and has not failed it.
    pub fn has(&self, opcode: u16) -> bool {
        bits::has(&self.commands, opcode)
    }

    /// Takes `opcode` out of what R has.
    pub(crate) fn clear(&mut self, opcode: u16) {
        bits::clear(&mut self.commands, opcode);
    }

    /// Byte `at` of feature page `page`, zero past what R gave.
    fn feature(&self, page: usize, at: usize) -> u8 {
        self.features.get(page).map_or(0, |p| u8_at(p, at))
    }

    /// What `stack` is told R can do: Read Local Supported Commands' octets.
    pub fn commands_for(&self, stack: Stack) -> [u8; 64] {
        match stack {
            Stack::Host => self.commands,
            Stack::Guest => {
                let mut out = [0; 64];
                let advertising: &[u16] = if self.sets_for(Stack::Guest) > 0 {
                    GUEST_ADVERTISING.as_slice()
                } else {
                    &[]
                };
                let extended: &[u16] = if self.uses_sets && self.guest_sets() > 0 {
                    EXTENDED.as_slice()
                } else {
                    &[]
                };
                let sco: &[u16] = if self.guest_sco() {
                    GUEST_SCO.as_slice()
                } else {
                    &[]
                };
                let bredr = GUEST_BREDR
                    .iter()
                    .chain(&GUEST_CLASSIC)
                    .chain(&GUEST_INQUIRY)
                    .chain(sco)
                    .chain(extended);
                for &op in GUEST_COMMANDS.iter().chain(bredr).chain(advertising) {
                    if self.has(op) {
                        bits::set(&mut out, op);
                    }
                }
                out
            }
        }
    }

    /// The LE features `stack` is told: the guest's are those of [`GUEST_LE_FEATURES`] whose
    /// commands it is told.
    fn le_features_for(&self, stack: Stack) -> [u8; 8] {
        if stack == Stack::Host {
            return self.le_features;
        }
        let has = u64::from_le_bytes(self.le_features);
        let commands = self.commands_for(stack);
        let mut out = 0u64;
        for (bit, needs) in GUEST_LE_FEATURES {
            let mask = 1u64.checked_shl(u32::from(bit)).unwrap_or(0);
            if needs.iter().all(|op| bits::has(&commands, *op)) {
                out |= has & mask;
            }
        }
        out.to_le_bytes()
    }

    /// The link manager's features of page `page` that `stack` is told: the guest's are those of
    /// [`GUEST_LMP_FEATURES`] whose commands it is told, but for page 1.
    fn features_for(&self, stack: Stack, page: usize) -> [u8; 8] {
        let own = self.features.get(page).copied().unwrap_or_default();
        if stack == Stack::Host || page == 1 {
            return own;
        }
        let commands = self.commands_for(stack);
        let mut out = 0u64;
        for (_, bit, needs) in GUEST_LMP_FEATURES.iter().filter(|(p, ..)| *p == page) {
            if needs.iter().all(|op| bits::has(&commands, *op)) {
                out |= 1u64.checked_shl(u32::from(*bit)).unwrap_or(0);
            }
        }
        (out & u64::from_le_bytes(own)).to_le_bytes()
    }

    /// Whether the arbiter answers a stack's `opcode` itself, from its claims, once it has them.
    pub fn reads(opcode: u16) -> bool {
        READS.contains(&opcode)
    }

    /// The arbiter's own answer to `stack`'s `command`, its status first, where it answers it
    /// without R: a read of R's claims, or a command R was learned not to do and the kernel
    /// would not send it.
    pub fn answer(&self, stack: Stack, command: &Command) -> Option<Vec<u8>> {
        let with = |returns: &[u8]| {
            let mut out = vec![hci::SUCCESS];
            out.extend_from_slice(returns);
            Some(out)
        };
        if command.opcode == 0x0c7c && self.answers_payload_timeout {
            let [lo, hi] = hci::handle_at(&command.params, 0).to_le_bytes();
            return with(&[lo, hi]);
        }
        if !Claims::reads(command.opcode) {
            return None;
        }
        match command.opcode {
            0x1001 => with(&self.version),
            0x1002 => with(&self.commands_for(stack)),
            0x1003 => with(&self.features_for(stack, 0)),
            0x1004 => {
                let page = u8_at(&command.params, 0);
                let at = usize::from(page);
                let kept =
                    (at < PAGES && page <= self.max_page).then(|| self.features_for(stack, at));
                let mut out = vec![
                    if kept.is_some() {
                        hci::SUCCESS
                    } else {
                        INVALID_PARAMETERS
                    },
                    page,
                    self.max_page,
                ];
                out.extend_from_slice(&kept.unwrap_or_default());
                Some(out)
            }
            0x1005 => with(&self.buffers_for(stack)),
            0x1009 => with(&self.address),
            0x2002 => with(&self.le_buffers_for(stack)),
            0x2003 => with(&self.le_features_for(stack)),
            0x200f => self.accept_list.and_then(|n| with(&[n])),
            0x202a => self.resolving_list.and_then(|n| with(&[n])),
            0x203a if self.extended_advertising() => with(&self.max_advertising_data),
            0x203b if self.extended_advertising() => with(&[self.sets_for(stack)]),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests;
