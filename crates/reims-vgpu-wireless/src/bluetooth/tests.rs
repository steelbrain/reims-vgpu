use super::commands::{self, KNOWN, UNKNOWN_COMMAND, lookup, supported_commands};
use super::device::answer_line;
use super::h4::{self, Framer, Packet};
use super::identity;
use super::{Config, Device, MAX_PENDING};
use crate::backplane::{CONFIG_METHOD_ARGC, CONFIG_METHOD_ARGS, CONFIG_METHOD_NAME};

const ADDRESS: [u8; 6] = [0x01, 0x02, 0x03, 0x04, 0x05, 0x06];

fn device() -> Device {
    Device::new(Config { address: ADDRESS })
}

/// The H4 bytes of a command.
fn command(opcode: u16, params: &[u8]) -> Vec<u8> {
    let mut out = vec![h4::COMMAND];
    out.extend_from_slice(&opcode.to_le_bytes());
    out.push(u8::try_from(params.len()).unwrap_or(u8::MAX));
    out.extend_from_slice(params);
    out
}

/// Everything the device has for the guest.
fn drain(d: &Device) -> Vec<u8> {
    let mut buf = vec![0u8; d.pending()];
    let n = d.read(&mut buf);
    buf.truncate(n);
    buf
}

/// Sends one command and returns its Command Complete's return parameters, after checking the
/// event's frame: its kind byte, code, length, one command allowed and the opcode.
fn ask(d: &Device, opcode: u16, params: &[u8]) -> Vec<u8> {
    d.write(&command(opcode, params));
    let out = drain(d);
    assert!(
        out.len() >= 6,
        "a Command Complete for {opcode:#06x}: {out:02x?}"
    );
    assert_eq!(out[0], h4::EVENT);
    assert_eq!(out[1], commands::COMMAND_COMPLETE);
    assert_eq!(usize::from(out[2]), out.len() - 3);
    assert_eq!(out[3], 1);
    assert_eq!(u16::from_le_bytes([out[4], out[5]]), opcode);
    out[6..].to_vec()
}

/// A device's count of `name` under `label`.
fn count(d: &Device, label: &str, name: &str) -> (u64, u64) {
    d.counts()
        .into_iter()
        .find(|(l, n, _, _)| *l == label && n == name)
        .map_or((0, 0), |(_, _, c, b)| (c, b))
}

/// Writes one ACPI method's call through the config registers, as the node's stub does.
fn call(d: &Device, name: &str, args: &[u32]) {
    d.config_write(
        CONFIG_METHOD_ARGC,
        u32::try_from(args.len()).unwrap_or(0),
        4,
    );
    for (i, a) in (0u32..).zip(args) {
        d.config_write(CONFIG_METHOD_ARGS + 4 * i, *a, 4);
    }
    let mut n = [0u8; 4];
    n.copy_from_slice(&name.as_bytes()[..4]);
    d.config_write(CONFIG_METHOD_NAME, u32::from_le_bytes(n), 4);
}

/// The framer gives a command once its last parameter came, however the bytes are split, skips
/// data packets whole by their headers' lengths, and drops a byte that names no kind
#[test]
fn framer_frames_commands_and_skips_the_rest() {
    let mut f = Framer::default();
    let mut bytes = command(0x0c13, &[b'a'; 5]);
    bytes.extend_from_slice(&[h4::ACL, 0x01, 0x20, 0x03, 0x00, 9, 9, 9]);
    bytes.push(0x77);
    bytes.extend_from_slice(&[h4::ISO, 0x01, 0x00, 0x02, 0xc0, 1, 2]);
    bytes.extend_from_slice(&[h4::SCO, 0x01, 0x00, 0x00]);
    bytes.extend_from_slice(&command(commands::RESET, &[]));
    let mut packets = Vec::new();
    for chunk in bytes.chunks(3) {
        packets.extend(f.feed(chunk));
    }
    assert_eq!(
        packets,
        vec![
            Packet::Command {
                opcode: 0x0c13,
                params: vec![b'a'; 5],
            },
            Packet::Skipped {
                kind: h4::ACL,
                len: 3
            },
            Packet::Unframed(0x77),
            Packet::Skipped {
                kind: h4::ISO,
                len: 2
            },
            Packet::Skipped {
                kind: h4::SCO,
                len: 0
            },
            Packet::Command {
                opcode: commands::RESET,
                params: Vec::new(),
            },
        ]
    );
    assert!(f.idle());
}

/// An event's bytes are its kind byte, code, length and parameters
#[test]
fn events_are_framed() {
    assert_eq!(h4::event(0x0e, &[1, 2]), vec![h4::EVENT, 0x0e, 2, 1, 2]);
}

/// The bit of each command the model answers in the map of supported commands (octet × 8 +
/// bit), as the Core specification's table gives it (Vol 4, Part E, 6.27), or None where the
/// table has no bit for the command. Kept apart from [`KNOWN`], which the tests check against it.
const SPEC_BITS: &[(u16, Option<u16>)] = &[
    (0x080e, Some(43)),  // HCI_Read_Default_Link_Policy_Settings
    (0x080f, Some(44)),  // HCI_Write_Default_Link_Policy_Settings
    (0x0c01, Some(46)),  // HCI_Set_Event_Mask
    (0x0c03, Some(47)),  // HCI_Reset
    (0x0c05, Some(48)),  // HCI_Set_Event_Filter
    (0x0c0a, Some(51)),  // HCI_Write_PIN_Type
    (0x0c0d, Some(53)),  // HCI_Read_Stored_Link_Key
    (0x0c12, Some(55)),  // HCI_Delete_Stored_Link_Key
    (0x0c13, Some(56)),  // HCI_Write_Local_Name
    (0x0c14, Some(57)),  // HCI_Read_Local_Name
    (0x0c16, Some(59)),  // HCI_Write_Connection_Accept_Timeout
    (0x0c18, Some(61)),  // HCI_Write_Page_Timeout
    (0x0c19, Some(62)),  // HCI_Read_Scan_Enable
    (0x0c1a, Some(63)),  // HCI_Write_Scan_Enable
    (0x0c1b, Some(64)),  // HCI_Read_Page_Scan_Activity
    (0x0c1c, Some(65)),  // HCI_Write_Page_Scan_Activity
    (0x0c1d, Some(66)),  // HCI_Read_Inquiry_Scan_Activity
    (0x0c1e, Some(67)),  // HCI_Write_Inquiry_Scan_Activity
    (0x0c1f, Some(68)),  // HCI_Read_Authentication_Enable
    (0x0c23, Some(72)),  // HCI_Read_Class_Of_Device
    (0x0c24, Some(73)),  // HCI_Write_Class_Of_Device
    (0x0c25, Some(74)),  // HCI_Read_Voice_Setting
    (0x0c26, Some(75)),  // HCI_Write_Voice_Setting
    (0x0c31, Some(85)),  // HCI_Set_Controller_To_Host_Flow_Control
    (0x0c33, Some(86)),  // HCI_Host_Buffer_Size
    (0x0c44, Some(102)), // HCI_Read_Inquiry_Mode
    (0x0c45, Some(103)), // HCI_Write_Inquiry_Mode
    (0x0c46, Some(104)), // HCI_Read_Page_Scan_Type
    (0x0c51, Some(136)), // HCI_Read_Extended_Inquiry_Response
    (0x0c52, Some(137)), // HCI_Write_Extended_Inquiry_Response
    (0x0c55, Some(141)), // HCI_Read_Simple_Pairing_Mode
    (0x0c56, Some(142)), // HCI_Write_Simple_Pairing_Mode
    (0x0c58, Some(144)), // HCI_Read_Inquiry_Response_Transmit_Power_Level
    (0x0c5a, Some(146)), // HCI_Read_Default_Erroneous_Data_Reporting
    (0x0c5b, Some(147)), // HCI_Write_Default_Erroneous_Data_Reporting
    (0x0c63, Some(178)), // HCI_Set_Event_Mask_Page_2
    (0x0c6c, Some(197)), // HCI_Read_LE_Host_Support
    (0x0c6d, Some(198)), // HCI_Write_LE_Host_Support
    (0x0c79, Some(258)), // HCI_Read_Secure_Connections_Host_Support
    (0x0c7a, Some(259)), // HCI_Write_Secure_Connections_Host_Support
    (0x1001, Some(115)), // HCI_Read_Local_Version_Information
    (0x1002, None),      // HCI_Read_Local_Supported_Commands: no bit of its own
    (0x1003, Some(117)), // HCI_Read_Local_Supported_Features
    (0x1004, Some(118)), // HCI_Read_Local_Extended_Features
    (0x1005, Some(119)), // HCI_Read_Buffer_Size
    (0x1009, Some(121)), // HCI_Read_BD_ADDR
    (0x100b, Some(237)), // HCI_Read_Local_Supported_Codecs
    (0x2001, Some(200)), // HCI_LE_Set_Event_Mask
    (0x2002, Some(201)), // HCI_LE_Read_Buffer_Size [v1]
    (0x2003, Some(202)), // HCI_LE_Read_Local_Supported_Features
    (0x2005, Some(204)), // HCI_LE_Set_Random_Address
    (0x2006, Some(205)), // HCI_LE_Set_Advertising_Parameters
    (0x2007, Some(206)), // HCI_LE_Read_Advertising_Physical_Channel_Tx_Power
    (0x2008, Some(207)), // HCI_LE_Set_Advertising_Data
    (0x2009, Some(208)), // HCI_LE_Set_Scan_Response_Data
    (0x200a, Some(209)), // HCI_LE_Set_Advertising_Enable
    (0x200b, Some(210)), // HCI_LE_Set_Scan_Parameters
    (0x200c, Some(211)), // HCI_LE_Set_Scan_Enable
    (0x200f, Some(214)), // HCI_LE_Read_Filter_Accept_List_Size
    (0x2018, Some(223)), // HCI_LE_Rand
    (0x201c, Some(227)), // HCI_LE_Read_Supported_States
    (0x2023, Some(271)), // HCI_LE_Read_Suggested_Default_Data_Length
    (0x2024, Some(272)), // HCI_LE_Write_Suggested_Default_Data_Length
    (0x2029, Some(277)), // HCI_LE_Clear_Resolving_List
    (0x202a, Some(278)), // HCI_LE_Read_Resolving_List_Size
    (0x202f, Some(283)), // HCI_LE_Read_Maximum_Data_Length
];

/// The known table is the specification's: the same commands as [`SPEC_BITS`], each with its
/// bit, no opcode twice, and the map of supported commands sets exactly their bits
#[test]
fn known_table_bits_are_the_specifications() {
    assert_eq!(KNOWN.len(), SPEC_BITS.len());
    for k in KNOWN {
        let spec: Vec<_> = SPEC_BITS.iter().filter(|(o, _)| *o == k.opcode).collect();
        assert_eq!(spec.len(), 1, "{k:?} is not in SPEC_BITS once");
        assert_eq!(
            k.bit, spec[0].1,
            "{k:?}: the specification's bit is {:?}",
            spec[0].1
        );
        assert_eq!(
            KNOWN.iter().filter(|o| o.opcode == k.opcode).count(),
            1,
            "{k:?}"
        );
    }
    let map = supported_commands();
    let set: u32 = map.iter().map(|b| b.count_ones()).sum();
    let with_bits = SPEC_BITS.iter().filter(|(_, b)| b.is_some()).count();
    assert_eq!(usize::try_from(set).unwrap_or(0), with_bits);
    for bit in SPEC_BITS.iter().filter_map(|(_, b)| *b) {
        assert_ne!(map[usize::from(bit / 8)] & (1 << (bit % 8)), 0, "bit {bit}");
    }
    // Read Local Supported Commands has no bit: octet 14 bit 4 is reserved.
    assert_eq!(map[14] & 0x10, 0);
}

/// Every opcode outside the vendor group is answered Unknown HCI Command exactly where it has no
/// entry in the known table; an entry's opcode is answered, its bit set in the map Read Local
/// Supported Commands answers (Read Local Supported Commands itself has none), and a set bit
/// is one entry's
#[test]
fn supported_commands_map_and_answers_agree() {
    let map = supported_commands();
    let set = |bit: u16| map[usize::from(bit / 8)] & (1 << (bit % 8)) != 0;
    let mut c = commands::Controller::new(ADDRESS);
    let mut answered = 0;
    for opcode in 0..=u16::MAX {
        if commands::is_vendor(opcode) {
            continue;
        }
        let (out, effect) = c.command(opcode, &[0; 8]);
        let unknown = matches!(effect, commands::Effect::Unknown);
        assert_eq!(
            unknown,
            out == [UNKNOWN_COMMAND],
            "{opcode:#06x}: {out:02x?}"
        );
        match lookup(opcode) {
            Some(k) => {
                assert!(!unknown, "{opcode:#06x} is known and answered Unknown");
                match k.bit {
                    Some(bit) => assert!(set(bit), "{opcode:#06x}: its bit {bit} is clear"),
                    None => assert_eq!(opcode, 0x1002),
                }
                answered += 1;
            }
            None => assert!(
                unknown,
                "{opcode:#06x} is not known and answered {out:02x?}"
            ),
        }
    }
    assert_eq!(answered, KNOWN.len());
    for bit in 0..(64 * 8) {
        if set(bit) {
            let owners: Vec<_> = KNOWN.iter().filter(|k| k.bit == Some(bit)).collect();
            assert_eq!(owners.len(), 1, "bit {bit}: {owners:?}");
        }
    }
}

/// Set Controller To Host Flow Control is claimed (octet 10 bit 5) and takes only the value that
/// asks nothing of the model, off (0), with success; flow control on (1 to 3) would oblige it to
/// honour the host's buffer credits, which it does not, and gets Unsupported Feature or
/// Parameter Value; a reserved value gets Invalid HCI Command Parameters
#[test]
fn flow_control_takes_only_off() {
    assert_eq!(supported_commands()[10] & 0x20, 0x20);
    let d = device();
    for (value, status) in [
        (0x00, 0x00),
        (0x01, 0x11),
        (0x02, 0x11),
        (0x03, 0x11),
        (0x04, 0x12),
        (0xff, 0x12),
    ] {
        assert_eq!(ask(&d, 0x0c31, &[value]), vec![status], "{value:#04x}");
    }
    assert_eq!(count(&d, "commands", "command 0x0c31"), (6, 6));
    let mut c = commands::Controller::new(ADDRESS);
    assert_eq!(c.command(0x0c31, &[0x00]).0, vec![0x00]);
    assert_eq!(c.command(0x0c31, &[0x01]).0, vec![0x11]);
    assert_eq!(c.flow_control, 0);
}

/// Write and Read Default Erroneous Data Reporting are claimed (octet 18 bits 3 and 2): the write
/// takes disabled (0) or enabled (1) and keeps it, the read answers the kept value, a reserved
/// value gets Invalid HCI Command Parameters and leaves it, and HCI Reset puts back disabled
#[test]
fn erroneous_data_reporting_keeps_its_value() {
    let map = supported_commands();
    assert_eq!(map[18] & 0x0c, 0x0c);
    let d = device();
    assert_eq!(ask(&d, 0x0c5a, &[]), vec![0, 0]);
    assert_eq!(ask(&d, 0x0c5b, &[0x01]), vec![0]);
    assert_eq!(ask(&d, 0x0c5a, &[]), vec![0, 1]);
    assert_eq!(ask(&d, 0x0c5b, &[0x02]), vec![0x12]);
    assert_eq!(ask(&d, 0x0c5a, &[]), vec![0, 1]);
    assert_eq!(ask(&d, 0x0c5b, &[0x00]), vec![0]);
    assert_eq!(ask(&d, 0x0c5a, &[]), vec![0, 0]);
    assert_eq!(ask(&d, 0x0c5b, &[0x01]), vec![0]);
    assert_eq!(ask(&d, commands::RESET, &[]), vec![0]);
    assert_eq!(ask(&d, 0x0c5a, &[]), vec![0, 0]);
}

/// The model alone carries no synchronous data: it knows no command that sets up or accepts a
/// synchronous connection, and drops the host's HCI Synchronous Data packets, sending nothing
/// back. Write Default Erroneous Data Reporting keeps its enabled value only because of this: a
/// model that carries synchronous data must set the Packet_Status_Flag of the packets it sends
/// as the Core specification says (Vol 4 Part E, 5.4.3), at the 0x0c5b handler in commands.rs.
/// While it shares the host's adapter, the guest's synchronous links, their data and its Write
/// Default Erroneous Data Reporting all go to the arbiter, which keeps the guest's reporting for
/// the packets it sends the guest; the model's own value is then unused
#[test]
fn no_synchronous_transport() {
    const WHY: &str = "the model carries synchronous data now: enabled erroneous data reporting \
                       (0x0c5b) must set the Packet_Status_Flag, see its handler in commands.rs";
    // Setup, Accept, Enhanced Setup and Enhanced Accept Synchronous Connection.
    for opcode in [0x0428, 0x0429, 0x043d, 0x043e] {
        assert!(lookup(opcode).is_none(), "{opcode:#06x}: {WHY}");
    }
    let d = device();
    d.write(&[h4::SCO, 0x01, 0x00, 0x03, 0xaa, 0xbb, 0xcc]);
    assert_eq!(d.pending(), 0, "{WHY}");
    assert_eq!(
        count(&d, "other", "SCO data from the host"),
        (1, 3),
        "{WHY}"
    );
}

/// Read Local Version Information's Command Complete has the specification's layout: 12
/// parameter bytes, one command allowed, the opcode, then the status, HCI_Version,
/// HCI_Subversion (2), LMP_Version, Company_Identifier (2) and LMP_Subversion (2)
#[test]
fn read_local_version_event_has_the_specifications_layout() {
    let d = device();
    d.write(&command(0x1001, &[]));
    let [sub_lo, sub_hi] = identity::HCI_REVISION.to_le_bytes();
    let [co_lo, co_hi] = identity::COMPANY.to_le_bytes();
    let [lmp_lo, lmp_hi] = identity::LMP_SUBVERSION.to_le_bytes();
    assert_eq!(
        drain(&d),
        vec![
            h4::EVENT,
            commands::COMMAND_COMPLETE,
            12,
            1,
            0x01,
            0x10,
            0x00,
            identity::HCI_VERSION,
            sub_lo,
            sub_hi,
            identity::LMP_VERSION,
            co_lo,
            co_hi,
            lmp_lo,
            lmp_hi,
        ]
    );
}

/// Read Local OOB Data, which the model has no pairing data for, is not claimed: its bit (octet
/// 17 bit 7) is clear and it answers Unknown HCI Command
#[test]
fn read_local_oob_data_is_not_claimed() {
    assert!(lookup(0x0c57).is_none());
    assert_eq!(supported_commands()[17] & 0x80, 0);
    let d = device();
    assert_eq!(ask(&d, 0x0c57, &[]), vec![UNKNOWN_COMMAND]);
}

/// The scan activities and the LE suggested default data length read what the host last wrote,
/// the specification's defaults before any write and again after HCI Reset
#[test]
fn scan_activity_and_default_data_length_keep_their_writes() {
    let d = device();
    let defaults = [
        (0x0c1b, [0x00, 0x08, 0x12, 0x00]),
        (0x0c1d, [0x00, 0x10, 0x12, 0x00]),
        (0x2023, [0x1b, 0x00, 0x48, 0x01]),
    ];
    for (read, value) in defaults {
        assert_eq!(
            ask(&d, read, &[]),
            [&[0][..], &value].concat(),
            "{read:#06x}"
        );
    }
    let writes = [
        (0x0c1c, 0x0c1b, [0x00, 0x04, 0x24, 0x00]),
        (0x0c1e, 0x0c1d, [0x00, 0x02, 0x18, 0x00]),
        (0x2024, 0x2023, [0xfb, 0x00, 0x90, 0x42]),
    ];
    for (write, read, value) in writes {
        assert_eq!(ask(&d, write, &value), vec![0], "{write:#06x}");
        assert_eq!(
            ask(&d, read, &[]),
            [&[0][..], &value].concat(),
            "{read:#06x}"
        );
    }
    assert_eq!(ask(&d, commands::RESET, &[]), vec![0]);
    for (read, value) in defaults {
        assert_eq!(
            ask(&d, read, &[]),
            [&[0][..], &value].concat(),
            "{read:#06x}"
        );
    }
}

/// HCI Reset answers success; the controller's settings go back to their defaults, its address
/// stays
#[test]
fn reset_acts() {
    let d = device();
    assert_eq!(ask(&d, 0x0c1a, &[3]), vec![0]);
    assert_eq!(ask(&d, 0x0c19, &[]), vec![0, 3]);
    assert_eq!(ask(&d, commands::RESET, &[]), vec![0]);
    assert_eq!(ask(&d, 0x0c19, &[]), vec![0, 0]);
    assert_eq!(ask(&d, 0x1009, &[]), [&[0][..], &ADDRESS].concat());
    assert_eq!(count(&d, "patch", "HCI Reset"), (1, 0));
    assert_eq!(count(&d, "commands", "command 0x0c03"), (1, 0));
}

/// The identity reads answer the identity module's values, the same on every read
#[test]
fn identity_reads_answer_the_identity() {
    let d = device();
    let version = ask(&d, 0x1001, &[]);
    assert_eq!(version.len(), 9);
    assert_eq!(version[1], identity::HCI_VERSION);
    assert_eq!(
        u16::from_le_bytes([version[2], version[3]]),
        identity::HCI_REVISION
    );
    assert_eq!(version[4], identity::LMP_VERSION);
    assert_eq!(
        u16::from_le_bytes([version[5], version[6]]),
        identity::COMPANY
    );
    assert_eq!(
        u16::from_le_bytes([version[7], version[8]]),
        identity::LMP_SUBVERSION
    );
    assert_eq!(ask(&d, 0x1001, &[]), version);
    let config = ask(&d, commands::VENDOR_READ_CONFIG, &[]);
    assert_eq!(config, [&[0][..], &identity::VENDOR_CONFIG].concat());
    assert_eq!(
        ask(&d, 0x1003, &[]),
        [&[0][..], &identity::FEATURES].concat()
    );
    let commands_map = ask(&d, 0x1002, &[]);
    assert_eq!(commands_map, [&[0][..], &supported_commands()].concat());
    let buffers = ask(&d, 0x1005, &[]);
    assert_eq!(
        u16::from_le_bytes([buffers[1], buffers[2]]),
        identity::ACL_BUFFERS.0
    );
    assert_eq!(ask(&d, 0x2002, &[]), vec![0, 251, 0, 8]);
    // The vendor read of the configuration acts: it is not counted as acknowledged only.
    assert_eq!(count(&d, "acknowledged", "vendor 0xfc79"), (0, 0));
}

/// LE Read Advertising Physical Channel Tx Power answers the model's figure, which lies in the
/// specification's range for the parameter, -127 to +20 dBm
#[test]
fn le_advertising_tx_power_is_the_models_figure() {
    let d = device();
    let power = identity::LE_ADVERTISING_TX_POWER;
    assert!((-127..=20).contains(&power));
    assert_eq!(ask(&d, 0x2007, &[]), vec![0, power as u8]);
    assert_eq!(ask(&d, 0x2007, &[]), vec![0, 0x04]);
}

/// Read Local Extended Features answers by the page asked, and the line the device logs at a
/// page's first ask names the page sent and every byte answered
#[test]
fn extended_features_answer_is_logged_by_page() {
    let mut c = commands::Controller::new(ADDRESS);
    let (page0, effect) = c.command(0x1004, &[0]);
    assert_eq!(effect, commands::Effect::FeaturesPage(0));
    assert_eq!(
        page0,
        [&[0, 0, identity::MAX_FEATURE_PAGE][..], &identity::FEATURES].concat()
    );
    assert_eq!(
        answer_line(0x1004, &[0], &page0),
        "wireless: bluetooth command 0x1004 sent 00; answered 00 00 01 a7 00 00 46 40 00 0b 80"
    );
    c.command(0x0c56, &[1]);
    c.command(0x0c6d, &[1, 0]);
    let (page1, effect) = c.command(0x1004, &[1]);
    assert_eq!(effect, commands::Effect::FeaturesPage(1));
    assert_eq!(
        answer_line(0x1004, &[1], &page1),
        "wireless: bluetooth command 0x1004 sent 01; answered 00 01 01 03 00 00 00 00 00 00 00"
    );
}

/// The first ask of a command the model does not know, and of each vendor command (each kind of
/// 0xfcfe apart), is logged with the bytes sent and answered; a second ask, the patch's blocks
/// and a known standard command are not; a standard command's line and the address the host
/// writes show only how many bytes were sent
#[test]
fn unknown_and_vendor_commands_log_their_bytes_at_their_first_ask() {
    let d = device();
    crate::test_log::start();
    ask(&d, 0xf007, &[0x01]);
    ask(&d, 0xf007, &[0x01]);
    ask(&d, commands::VENDOR_FCFE, &[4]);
    ask(&d, commands::VENDOR_FCFE, &[4]);
    ask(&d, commands::VENDOR_FCFE, &[7]);
    ask(&d, commands::VENDOR_WRITE_PATCH, &[0, 0, 0, 0, 1, 2]);
    ask(&d, commands::VENDOR_WRITE_ADDRESS, &[1, 2, 3, 4, 5, 6]);
    ask(&d, 0x0401, &[0x33, 0x8b, 0x9e, 8, 0]);
    ask(&d, commands::RESET, &[]);
    let lines: Vec<String> = crate::test_log::lines()
        .into_iter()
        .filter(|l| l.starts_with("wireless: bluetooth command 0x"))
        .collect();
    assert_eq!(
        lines,
        [
            "wireless: bluetooth command 0xf007 sent 01; answered 01",
            "wireless: bluetooth command 0xfcfe sent 04; answered 00 04 00 02",
            "wireless: bluetooth command 0xfcfe sent 07; answered 00 07 00 00",
            "wireless: bluetooth command 0xfc01 sent 6 bytes, not shown; answered 00",
            "wireless: bluetooth command 0x0401 sent 5 bytes, not shown; answered 01",
        ]
    );
}

/// Every known command's answer has the specification's length, its status success
#[test]
fn known_commands_answer_their_lengths() {
    let d = device();
    for k in KNOWN {
        let r = ask(&d, k.opcode, &[0; 8]);
        assert_eq!(r.len(), k.returns, "{k:?}");
        assert_eq!(r[0], 0, "{k:?}");
    }
}

/// A standard command the model does not know is refused as unknown, and counted by opcode
#[test]
fn unknown_commands_are_refused_and_counted() {
    let d = device();
    assert!(lookup(0x0401).is_none());
    assert_eq!(
        ask(&d, 0x0401, &[0x33, 0x8b, 0x9e, 8, 0]),
        vec![UNKNOWN_COMMAND]
    );
    assert_eq!(count(&d, "commands", "command 0x0401"), (1, 5));
}

/// The patch is acknowledged: each block counted with its bytes and dropped, each vendor command
/// that does not act counted by opcode, and the launch restarts the controller, which goes back
/// to its configured address
#[test]
fn patch_is_acknowledged_and_counted() {
    let d = device();
    assert_eq!(ask(&d, 0xfc18, &[0, 0, 0x00, 0x87, 0x93, 0x03]), vec![0]);
    assert_eq!(ask(&d, 0xfc2e, &[]), vec![0]);
    for _ in 0..3 {
        let mut block = vec![0x00, 0x00, 0x20, 0x00];
        block.extend_from_slice(&[0xab; 100]);
        assert_eq!(ask(&d, commands::VENDOR_WRITE_PATCH, &block), vec![0]);
    }
    assert_eq!(ask(&d, 0xfc01, &[9, 9, 9, 9, 9, 9]), vec![0]);
    assert_eq!(d.address(), [9; 6]);
    assert_eq!(ask(&d, commands::VENDOR_LAUNCH_PATCH, &[0xff; 4]), vec![0]);
    assert_eq!(d.address(), ADDRESS);
    assert_eq!(count(&d, "patch", "patch block"), (3, 300));
    assert_eq!(
        count(&d, "patch", "restart after the patch's launch"),
        (1, 0)
    );
    assert_eq!(count(&d, "acknowledged", "vendor 0xfc18"), (1, 6));
    assert_eq!(count(&d, "acknowledged", "vendor 0xfc2e"), (1, 0));
    assert_eq!(count(&d, "acknowledged", "vendor 0xfc4c"), (3, 312));
    // The vendor commands that act are not in the acknowledged list.
    assert_eq!(count(&d, "acknowledged", "vendor 0xfc01"), (0, 0));
    assert_eq!(count(&d, "acknowledged", "vendor 0xfc4e"), (0, 0));
    // Any other vendor command is acknowledged and counted.
    assert_eq!(ask(&d, 0xfc99, &[1, 2]), vec![0]);
    assert_eq!(count(&d, "acknowledged", "vendor 0xfc99"), (1, 2));
}

/// The vendor command 0xfcfe asking kind 4, the controller's mode, gets the kind, a zero and
/// mode 2, the plain mode; any other kind gets the kind and two zeros, and is counted as
/// acknowledged; a command with no parameter byte is kind 0; resets and restarts change neither
#[test]
fn fcfe_is_answered_by_kind() {
    let d = device();
    assert_eq!(commands::FCFE_KIND_MODE, 4);
    assert_eq!(ask(&d, commands::VENDOR_FCFE, &[4]), vec![0, 4, 0, 2]);
    assert_eq!(ask(&d, commands::VENDOR_FCFE, &[7]), vec![0, 7, 0, 0]);
    assert_eq!(ask(&d, commands::VENDOR_FCFE, &[]), vec![0, 0, 0, 0]);
    assert_eq!(ask(&d, commands::RESET, &[]), vec![0]);
    d.reset();
    assert_eq!(ask(&d, commands::VENDOR_LAUNCH_PATCH, &[]), vec![0]);
    assert_eq!(ask(&d, commands::VENDOR_FCFE, &[4]), vec![0, 4, 0, 2]);
    assert_eq!(ask(&d, commands::VENDOR_FCFE, &[7]), vec![0, 7, 0, 0]);
    assert_eq!(count(&d, "acknowledged", "vendor 0xfcfe"), (3, 2));
}

/// What the host writes, the reads of it answer back
#[test]
fn writes_are_read_back() {
    let d = device();
    let mut name = vec![0u8; 248];
    name[..4].copy_from_slice(b"host");
    assert_eq!(ask(&d, 0x0c13, &name), vec![0]);
    assert_eq!(ask(&d, 0x0c14, &[]), [&[0][..], &name].concat());
    assert_eq!(ask(&d, 0x0c24, &[0x0c, 0x01, 0x1c]), vec![0]);
    assert_eq!(ask(&d, 0x0c23, &[]), vec![0, 0x0c, 0x01, 0x1c]);
    assert_eq!(ask(&d, 0x0c56, &[1]), vec![0]);
    assert_eq!(ask(&d, 0x0c6d, &[1, 0]), vec![0]);
    assert_eq!(
        ask(&d, 0x1004, &[1]),
        vec![0, 1, identity::MAX_FEATURE_PAGE, 0x03, 0, 0, 0, 0, 0, 0, 0]
    );
}

/// The guest reads the controller's bytes in pieces, in order
#[test]
fn bytes_are_read_in_order_in_pieces() {
    let d = device();
    d.write(&command(0x1009, &[]));
    let all = d.pending();
    assert_eq!(all, 3 + 3 + 7);
    let mut first = [0u8; 4];
    assert_eq!(d.read(&mut first), 4);
    assert_eq!(first, [h4::EVENT, commands::COMMAND_COMPLETE, 10, 1]);
    let rest = drain(&d);
    assert_eq!(rest.len(), all - 4);
    assert_eq!(&rest[rest.len() - 6..], &ADDRESS);
    assert_eq!(d.read(&mut first), 0);
}

/// A guest that stops reading cannot grow the device past its bound: the answers past it are
/// dropped whole and counted
#[test]
fn pending_bytes_are_bounded() {
    let d = device();
    let one = command(0x0c14, &[]);
    for _ in 0..(MAX_PENDING / 250 + 10) {
        d.write(&one);
    }
    assert!(d.pending() <= MAX_PENDING);
    assert_eq!(d.pending() % 255, 0);
    assert!(count(&d, "other", "answer dropped: the guest did not read").0 > 0);
}

/// The ACPI methods' calls are counted by name and arguments; BTRS resets the controller to
/// power-on: its address back to the configured one, and nothing left to read
#[test]
fn acpi_methods_are_counted_and_btrs_resets() {
    let d = device();
    call(&d, "BTRB", &[0]);
    call(&d, "BTLP", &[0]);
    assert_eq!(ask(&d, 0xfc01, &[7; 6]), vec![0]);
    d.write(&command(0x1009, &[]));
    assert!(d.pending() > 0);
    call(&d, "BTRS", &[]);
    assert_eq!(d.pending(), 0);
    assert_eq!(d.address(), ADDRESS);
    assert_eq!(count(&d, "methods", "BTRB called with (0x0)"), (1, 0));
    assert_eq!(count(&d, "methods", "BTLP called with (0x0)"), (1, 0));
    assert_eq!(count(&d, "methods", "BTRS called"), (1, 0));
    assert_eq!(count(&d, "patch", "power-on reset"), (1, 0));
    // A config write outside the method registers is counted, not taken as a call.
    d.config_write(0x40, 1, 4);
    assert_eq!(count(&d, "other", "config write 0x040"), (1, 0));
}

/// The machine's reset puts the controller back to power-on and keeps the counts
#[test]
fn machine_reset_keeps_counts() {
    let d = device();
    d.write(&command(commands::RESET, &[]));
    d.write(&[h4::COMMAND, 0x01]);
    d.reset();
    assert_eq!(d.pending(), 0);
    // The half-framed command was dropped: the next command frames from its first byte.
    assert_eq!(ask(&d, 0x1009, &[]), [&[0][..], &ADDRESS].concat());
    assert_eq!(count(&d, "commands", "command 0x0c03"), (1, 0));
    d.write_counts();
}
