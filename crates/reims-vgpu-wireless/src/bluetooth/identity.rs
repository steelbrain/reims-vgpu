//! What the controller presents as itself: its answers to the reads of its version, features and
//! buffers. Each value is the model's choice, and only has to stay the same from one read to the
//! next. They name version 5.0 of the Core specification and the company of the USB vendor ID the
//! host's adapter presents, with a firmware version that company's adapters are publicly
//! documented to report.

/// The HCI version Read Local Version Information answers: 0x09, version 5.0 of the Core
/// specification.
pub const HCI_VERSION: u8 = 0x09;

/// The HCI revision it answers: the firmware's build, 115, in its low 12 bits.
pub const HCI_REVISION: u16 = 0x0073;

/// The link manager's version it answers, the same version as the HCI's.
pub const LMP_VERSION: u8 = 0x09;

/// The company number it answers.
pub const COMPANY: u16 = 0x000f;

/// The link manager's subversion it answers: the firmware's version, 1.16.91, in its fields of 3,
/// 5 and 8 bits from the top.
pub const LMP_SUBVERSION: u16 = 0x305b;

/// The ACL buffers Read Buffer Size answers: their length in bytes and their number.
pub const ACL_BUFFERS: (u16, u16) = (1021, 8);

/// The SCO buffers it answers: their length in bytes and their number.
pub const SCO_BUFFERS: (u8, u16) = (64, 1);

/// The LE ACL buffers LE Read Buffer Size answers: their length in bytes and their number.
pub const LE_BUFFERS: (u16, u8) = (251, 8);

/// The link manager's features, page 0, Read Local Supported Features answers: 3- and 5-slot
/// packets, encryption, role switch, sniff mode, the 2 and 3 Mb/s rates, RSSI with inquiry
/// results, LE, extended inquiry response, LE and BR/EDR at once, secure simple pairing and the
/// extended feature pages.
pub const FEATURES: [u8; 8] = [0xa7, 0x00, 0x00, 0x46, 0x40, 0x00, 0x0b, 0x80];

/// The highest feature page Read Local Extended Features answers; page 1 is the host's, from
/// what the host last wrote (secure simple pairing, LE, secure connections).
pub const MAX_FEATURE_PAGE: u8 = 1;

/// The LE features LE Read Local Supported Features answers: LE encryption and link-layer
/// privacy, and no data packet length extension, as the arbiter tells the guest none of the host
/// adapter's.
pub const LE_FEATURES: [u8; 8] = [0x41, 0, 0, 0, 0, 0, 0, 0];

/// The LE states and roles LE Read Supported States answers.
pub const LE_STATES: [u8; 8] = [0xff, 0xff, 0xff, 0xff, 0xff, 0x03, 0, 0];

/// The size of the LE filter accept list and of the resolving list the model answers.
pub const LE_LIST_SIZE: u8 = 16;

/// The longest LE data length, in octets and in microseconds, the model answers for both
/// directions (LE Read Maximum Data Length).
pub const LE_MAX_DATA: (u16, u16) = (251, 2120);

/// The transmit power, in dBm, LE Read Advertising Physical Channel Tx Power answers: the
/// model's own figure, inside the range the specification gives the parameter, -127 to +20 dBm
/// (Core spec, Vol 4 Part E, 7.8.6).
pub const LE_ADVERTISING_TX_POWER: i8 = 4;
