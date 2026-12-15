use super::commands::{self, KNOWN, UNKNOWN_COMMAND, lookup, supported_commands};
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

/// Each known command's bit is set in the map of supported commands, no other bit is, and no
/// opcode is listed twice
#[test]
fn supported_commands_map_is_the_known_list() {
    let map = supported_commands();
    let set: u32 = map.iter().map(|b| b.count_ones()).sum();
    assert_eq!(usize::try_from(set).unwrap_or(0), KNOWN.len());
    for k in KNOWN {
        assert_ne!(map[usize::from(k.bit / 8)] & (1 << (k.bit % 8)), 0, "{k:?}");
        assert_eq!(
            KNOWN.iter().filter(|o| o.opcode == k.opcode).count(),
            1,
            "{k:?}"
        );
    }
    // Reset is octet 5 bit 7, Read BD_ADDR octet 15 bit 1 (the specification's table).
    assert_eq!(map[5] & 0x80, 0x80);
    assert_eq!(map[15] & 0x02, 0x02);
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

/// The vendor command 0xfcfe is acknowledged with one zero byte after the status until the host
/// sets another number, which the controller's resets and restarts keep; a number past what a
/// Command Complete event holds is refused; 0 is the walk
#[test]
fn fcfe_answer_carries_the_set_number_of_bytes() {
    let d = device();
    assert_eq!(commands::FCFE_RETURNS, 1);
    assert_eq!(ask(&d, commands::VENDOR_FCFE, &[1]), vec![0, 0]);
    assert!(d.set_fcfe_returns(4));
    assert_eq!(ask(&d, commands::VENDOR_FCFE, &[1]), vec![0; 5]);
    assert_eq!(ask(&d, commands::RESET, &[]), vec![0]);
    d.reset();
    assert_eq!(ask(&d, commands::VENDOR_LAUNCH_PATCH, &[]), vec![0]);
    assert_eq!(ask(&d, commands::VENDOR_FCFE, &[1]), vec![0; 5]);
    assert!(d.set_fcfe_returns(commands::MAX_RETURNS_AFTER_STATUS));
    let full = ask(&d, commands::VENDOR_FCFE, &[1]);
    assert_eq!(full.len(), 1 + commands::MAX_RETURNS_AFTER_STATUS);
    assert!(!d.set_fcfe_returns(commands::MAX_RETURNS_AFTER_STATUS + 1));
    assert_eq!(ask(&d, commands::VENDOR_FCFE, &[1]), full);
    assert_eq!(commands::FCFE_WALK, 0);
    assert!(d.set_fcfe_returns(commands::FCFE_WALK));
    assert_eq!(ask(&d, commands::VENDOR_FCFE, &[1]), vec![0, 1, 0, 0, 0]);
    assert_eq!(count(&d, "acknowledged", "vendor 0xfcfe"), (6, 6));
}

/// The walk answers each 0xfcfe with its parameter byte echoed past the status, then zeros, to
/// the next of its lengths, in turn and from the first again after the last; the controller's
/// resets, restarts and power-on keep its place, and setting the number again starts it over
#[test]
fn fcfe_walk_echoes_the_asked_kind_at_each_length() {
    let d = device();
    assert!(d.set_fcfe_returns(commands::FCFE_WALK));
    let walk = commands::FCFE_WALK_RETURNS;
    assert_eq!(walk[0], 4);
    for (i, &len) in walk.iter().chain(walk.iter().take(2)).enumerate() {
        match i {
            1 => assert_eq!(ask(&d, commands::RESET, &[]), vec![0]),
            2 => assert_eq!(ask(&d, commands::VENDOR_LAUNCH_PATCH, &[]), vec![0]),
            3 => d.reset(),
            _ => {}
        }
        let asked = 0x10 + u8::try_from(i).unwrap();
        let mut want = vec![0, asked];
        want.resize(1 + len, 0);
        assert_eq!(ask(&d, commands::VENDOR_FCFE, &[asked]), want, "answer {i}");
    }
    // A command with no parameter byte has a zero in its place.
    let mut want = vec![0; 1 + walk[2]];
    assert_eq!(ask(&d, commands::VENDOR_FCFE, &[]), want);
    assert!(d.set_fcfe_returns(commands::FCFE_WALK));
    want = vec![0; 1 + walk[0]];
    want[1] = 7;
    assert_eq!(ask(&d, commands::VENDOR_FCFE, &[7]), want);
    let n = u64::try_from(walk.len()).unwrap() + 4;
    assert_eq!(count(&d, "acknowledged", "vendor 0xfcfe"), (n, n - 1));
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
