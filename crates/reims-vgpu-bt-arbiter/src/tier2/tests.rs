use super::figures::{self, MS, PREEMPT_NS, Spread, Verdict};
use super::guest::{self, Heard, Reader};
use super::monitor::{self, Kind};
use super::{mgmt, mouse, peers, product};
use crate::hci;
use crate::virt::Virt;

/// The planner's term: the harness's feature is never a default, the harness's binary needs it,
/// no manifest turns it on for a product build, and the arbiter's own binary names none of it,
/// so the arbiter as shipped and the C library are built without it.
#[test]
fn testkit_stays_out_of_the_product() {
    let dir = std::path::PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let read = |p: &std::path::Path| std::fs::read_to_string(p).unwrap();
    let own = read(&dir.join("Cargo.toml"));
    let shipped = read(&dir.join("src/bin/reims-vgpu-bt-arbiter.rs"));
    let root = dir.join("../..").canonicalize().unwrap();
    let workspace = read(&root.join("Cargo.toml"));
    let mut others = vec![("Cargo.toml".to_owned(), workspace.clone())];
    let members = workspace
        .split("members = [")
        .nth(1)
        .and_then(|rest| rest.split(']').next())
        .unwrap();
    for member in members.split('"').skip(1).step_by(2) {
        if member != "crates/reims-vgpu-bt-arbiter" {
            let path = root.join(member).join("Cargo.toml");
            others.push((format!("{member}/Cargo.toml"), read(&path)));
        }
    }
    assert!(
        others
            .iter()
            .any(|(p, _)| p == "crates/reims-vgpu-c/Cargo.toml")
    );
    assert!(others.len() >= 9, "{}", others.len());
    let found = product::findings(&own, &others, &shipped);
    assert!(found.is_empty(), "{found:#?}");
}

/// The check finds each way the harness could reach a product build.
#[test]
fn the_product_check_finds_each_breach() {
    let own = "[features]\ndefault = [\"testkit\"]\ntestkit = []\n[[bin]]\nname = \"reims-vgpu-bt-tier2\"\n";
    let others = vec![(
        "crates/x/Cargo.toml".to_owned(),
        "[dependencies]\nreims-vgpu-bt-arbiter = { path = \"..\", features = [\"testkit\"] }\n[dev-dependencies]\nreims-vgpu-bt-arbiter = { path = \"..\", features = [\"testkit\"] }\n".to_owned(),
    )];
    let found = product::findings(own, &others, "use reims_vgpu_bt_arbiter::virt::Virt;");
    assert_eq!(found.len(), 4, "{found:#?}");
    assert!(found[2].contains("crates/x/Cargo.toml:2"));
}

#[test]
fn a_keyboard_report_carries_its_number_on_the_att_channel() {
    let f = peers::report(41);
    assert_eq!(f.len(), 4 + 3 + peers::REPORT_VALUE);
    assert_eq!(
        peers::numbered(&f, peers::NOTIFY, peers::REPORT_HANDLE),
        Some(41)
    );
    assert_eq!(
        peers::numbered(&f, peers::WRITE, peers::REPORT_HANDLE),
        None
    );
    assert_eq!(
        peers::numbered(&f, peers::NOTIFY, peers::AUDIO_HANDLE),
        None
    );
    assert_eq!(
        peers::numbered(&f[..8], peers::NOTIFY, peers::REPORT_HANDLE),
        None
    );
    let audio = peers::frame(&peers::pdu(
        peers::WRITE,
        peers::AUDIO_HANDLE,
        7,
        peers::AUDIO_PDU,
    ));
    assert_eq!(audio.len(), 4 + peers::AUDIO_PDU);
    assert_eq!(
        peers::numbered(&audio, peers::WRITE, peers::AUDIO_HANDLE),
        Some(7)
    );
}

#[test]
fn the_radio_shares_one_pool_of_eight_and_answers_the_kernel() {
    let caps = peers::caps();
    assert!(caps.kernel);
    assert_eq!(caps.le_buffers.1, 0);
    assert_eq!(caps.acl_buffers.1, 8);
    assert_eq!(peers::peers().len(), 3);
    assert!(reims_vgpu_wireless::bluetooth::sharing::valid_identity(
        peers::IDENTITY
    ));
}

#[test]
fn mgmt_commands_and_events_have_the_kernels_layout() {
    let c = mgmt::command(mgmt::Op::SetPowered, 1, &[1]);
    assert_eq!(c, vec![0x05, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01]);
    let add = mgmt::address(peers::KEYBOARD, mgmt::LE_PUBLIC, &[mgmt::AUTO_CONNECT]);
    assert_eq!(add.len(), 8);
    assert_eq!(mgmt::Op::AddDevice.code(), 0x0033);

    // Command Complete of Set Powered on index 1: settings 0x201.
    let e = [
        0x01, 0x00, 0x01, 0x00, 0x07, 0x00, 0x05, 0x00, 0x00, 0x01, 0x02, 0x00, 0x00,
    ];
    assert_eq!(
        mgmt::parse(&e),
        Some((
            1,
            mgmt::Event::Complete {
                opcode: 0x0005,
                status: 0,
                returns: vec![0x01, 0x02, 0x00, 0x00],
            }
        ))
    );
    assert_eq!(mgmt::parse(&e[..10]), None);
    let mut connected = vec![0x0b, 0x00, 0x02, 0x00, 13, 0x00];
    connected.extend_from_slice(&peers::KEYBOARD);
    connected.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0]);
    assert_eq!(
        mgmt::parse(&connected),
        Some((
            2,
            mgmt::Event::Connected {
                address: peers::KEYBOARD,
                kind: 1
            }
        ))
    );
    let mut gone = vec![0x0c, 0x00, 0x02, 0x00, 8, 0x00];
    gone.extend_from_slice(&peers::KEYBOARD);
    gone.extend_from_slice(&[1, mgmt::BY_REMOTE]);
    assert!(matches!(
        mgmt::parse(&gone),
        Some((
            2,
            mgmt::Event::Disconnected {
                reason: mgmt::BY_REMOTE,
                ..
            }
        ))
    ));
    assert_eq!(
        mgmt::parse(&[0x04, 0, 3, 0, 0, 0]),
        Some((3, mgmt::Event::IndexAdded))
    );

    let mut info = peers::R_PUBLIC.to_vec();
    info.extend_from_slice(&[0x0c, 0x02, 0x00]);
    info.extend_from_slice(&0x0000_0fffu32.to_le_bytes());
    info.extend_from_slice(&(mgmt::POWERED | mgmt::LE).to_le_bytes());
    info.extend_from_slice(&[0; 3 + 249 + 11]);
    let i = mgmt::info(&info).unwrap();
    assert_eq!(i.address, peers::R_PUBLIC);
    assert_eq!(i.current, mgmt::POWERED | mgmt::LE);
    assert_eq!(mgmt::info(&info[..16]), None);

    assert_eq!(mgmt::indexes(&[2, 0, 0, 0, 5, 0]), vec![0, 5]);
    assert_eq!(mgmt::indexes(&[3, 0, 0, 0]), vec![0]);
    let mut conns = vec![1, 0];
    conns.extend_from_slice(&peers::SINK);
    conns.push(1);
    assert_eq!(mgmt::connections(&conns), vec![(peers::SINK, 1)]);
    assert!(mgmt::connections(&[0, 0]).is_empty());
}

#[test]
fn monitor_packets_are_read_with_their_index_and_kind() {
    // An ACL packet the controller gave on index 1, carrying keyboard report 9.
    let frame = peers::report(9);
    let mut acl = vec![0x40, 0x20];
    acl.extend_from_slice(&u16::try_from(frame.len()).unwrap().to_le_bytes());
    acl.extend_from_slice(&frame);
    let mut bytes = vec![5, 0, 1, 0];
    bytes.extend_from_slice(&u16::try_from(acl.len()).unwrap().to_le_bytes());
    bytes.extend_from_slice(&acl);
    let p = monitor::parse(&bytes).unwrap();
    assert_eq!((p.kind, p.index), (Kind::AclRx, 1));
    assert_eq!(
        peers::numbered(p.acl_frame().unwrap(), peers::NOTIFY, peers::REPORT_HANDLE),
        Some(9)
    );
    assert_eq!(monitor::parse(&bytes[..bytes.len() - 1]), None);

    // A Command Status for LE Extended Create Connection, then a Command Complete for Read
    // Buffer Size with its returns.
    let status = [3, 0, 2, 0, 6, 0, hci::COMMAND_STATUS, 4, 0, 1, 0x43, 0x20];
    let p = monitor::parse(&status).unwrap();
    assert_eq!(p.answers(), Some((0x2043, 0)));
    let complete = [
        3,
        0,
        2,
        0,
        11,
        0,
        hci::COMMAND_COMPLETE,
        9,
        1,
        0x05,
        0x10,
        0,
        0xfd,
        0x03,
        64,
        6,
        0,
    ];
    let p = monitor::parse(&complete[..17]).unwrap();
    assert_eq!(p.answers(), Some((0x1005, 0)));
    assert_eq!(p.returns(0x1005), Some(&[0xfd, 0x03, 64, 6, 0][..]));
    assert_eq!(p.returns(0x2002), None);

    // An enhanced connection complete v2, a failed one.
    let mut le = vec![3, 0, 2, 0, 0, 0, hci::LE_META, 0, 0x29, 0x02, 0x40, 0x00];
    le[4] = u8::try_from(le.len() - 6).unwrap();
    le[7] = u8::try_from(le.len() - 8).unwrap();
    let p = monitor::parse(&le).unwrap();
    assert_eq!(p.le_connected(), Some((0x02, 0x0040)));
    let command = [2, 0, 2, 0, 3, 0, 0x43, 0x20, 0];
    assert_eq!(monitor::parse(&command).unwrap().command(), Some(0x2043));

    // A user channel on index 0 closing: its socket's cookie alone; a socket opening, and
    // anything else the monitor tells, have their own kinds.
    let close = [15, 0, 0, 0, 4, 0, 7, 0, 0, 0];
    assert_eq!(
        monitor::parse(&close).map(|p| (p.kind, p.index)),
        Some((Kind::Close, 0))
    );
    assert_eq!(Kind::of(14), Kind::Open);
    assert_eq!(Kind::of(16), Kind::Other(16));
}

#[test]
fn the_guest_hears_answers_reports_links_and_completions() {
    let mut r = Reader::default();
    let mut stream = hci::command_complete(0x1005, &[0, 0xfd, 0x03, 64, 2, 0, 0, 0]);
    stream.extend(hci::command_status(0x200d, 0));
    stream.extend(reims_vgpu_wireless::bluetooth::h4::event(
        hci::LE_META,
        &[
            0x01, 0x00, 0x41, 0x00, 0x00, 0x00, 1, 2, 3, 4, 5, 6, 0x18, 0, 0, 0, 0x48, 0, 0,
        ],
    ));
    stream.extend(reims_vgpu_wireless::bluetooth::h4::event(
        hci::NUMBER_OF_COMPLETED_PACKETS,
        &[1, 0x41, 0x00, 2, 0],
    ));
    stream.extend(reims_vgpu_wireless::bluetooth::h4::event(
        hci::LE_META,
        &[0x02, 1, 0, 0],
    ));
    stream.extend(reims_vgpu_wireless::bluetooth::h4::event(
        hci::DISCONNECTION_COMPLETE,
        &[0, 0x41, 0x00, 0x13],
    ));
    // Split across two reads.
    let (a, b) = stream.split_at(7);
    let mut heard = r.feed(a);
    heard.extend(r.feed(b));
    assert_eq!(
        heard,
        vec![
            Heard::Answer {
                opcode: 0x1005,
                status: 0,
                returns: vec![0xfd, 0x03, 64, 2, 0, 0, 0]
            },
            Heard::Answer {
                opcode: 0x200d,
                status: 0,
                returns: vec![]
            },
            Heard::Connected {
                status: 0,
                handle: 0x41
            },
            Heard::Completed(vec![(0x41, 2)]),
            Heard::Report,
            Heard::Disconnected(0x41),
        ]
    );
    assert_eq!(guest::create(peers::ABSENT, 0).len(), 25);
    assert_eq!(guest::hello(peers::IDENTITY).len(), 11);
    let acl = guest::acl(0x41, &[1, 2, 3]);
    assert_eq!(acl, vec![hci::ACL, 0x41, 0x20, 3, 0, 1, 2, 3]);
}

#[test]
fn percentiles_are_nearest_rank() {
    let s: Vec<u64> = (1..=100).collect();
    assert_eq!(figures::percentile(&s, 50), Some(50));
    assert_eq!(figures::percentile(&s, 99), Some(99));
    assert_eq!(figures::percentile(&[7], 99), Some(7));
    assert_eq!(figures::percentile(&[], 50), None);
    let sp = figures::spread(&[5, 1, 3]).unwrap();
    assert_eq!((sp.n, sp.p50, sp.p99, sp.max), (3, 3, 5, 5));
    assert_eq!(figures::gaps(&[10, 15, 30]), vec![5, 15]);
    assert!(figures::in_order(&[0, 1, 2], 3));
    assert!(!figures::in_order(&[0, 2, 1], 3));
    assert!(!figures::in_order(&[0, 1], 3));
}

fn sp(p50: u64, p99: u64, max: u64) -> Spread {
    Spread {
        n: 50,
        p50,
        p99,
        max,
    }
}

/// R1's line: beside within alone plus a second and two round trips, at p50 and p99, every round
/// connected.
#[test]
fn r1_passes_within_a_second_and_two_round_trips() {
    let alone = sp(100 * MS, 200 * MS, 250 * MS);
    let rtt = 2 * MS;
    let edge = sp(
        100 * MS + PREEMPT_NS + 2 * rtt,
        200 * MS + PREEMPT_NS + 2 * rtt,
        9_000 * MS,
    );
    assert_eq!(figures::r1(&alone, &edge, rtt, 0), Verdict::Pass);
    let over = sp(edge.p50 + 1, edge.p99, 0);
    assert_eq!(figures::r1(&alone, &over, rtt, 0), Verdict::Fail);
    assert_eq!(figures::r1(&alone, &alone, rtt, 1), Verdict::Fail);
}

/// Hole 3(a)'s line: a p50 at 1 ms fails; p99 and max under 1 ms pass; otherwise inconclusive,
/// never a pass.
#[test]
fn the_hop_passes_under_a_millisecond_and_its_tails_are_upper_bounds() {
    assert_eq!(figures::hop(&sp(100_000, 400_000, 900_000)), Verdict::Pass);
    assert_eq!(
        figures::hop(&sp(100_000, 400_000, MS)),
        Verdict::Inconclusive
    );
    assert_eq!(
        figures::hop(&sp(100_000, MS, 2 * MS)),
        Verdict::Inconclusive
    );
    assert_eq!(figures::hop(&sp(MS, MS, MS)), Verdict::Fail);
    assert_eq!(figures::audio_gap(10, 10, false), Verdict::Pass);
    assert_eq!(figures::audio_gap(10, 11, true), Verdict::Inconclusive);
    assert_eq!(figures::audio_gap(10, 11, false), Verdict::Fail);
    assert_eq!(
        Verdict::Pass.and(Verdict::Inconclusive),
        Verdict::Inconclusive
    );
    assert_eq!(Verdict::Fail.and(Verdict::Inconclusive), Verdict::Fail);
    assert_eq!(Verdict::Pass.and(Verdict::Pass).word(), "PASS");
}

/// Under a kernel's stack, the radio answers the kernel's init commands at the kernel's lengths,
/// keeps what its peers receive, lets a peer send, and records what it still answers Unknown.
#[test]
fn the_radio_answers_the_kernel_and_records_the_rest() {
    let mut r = Virt::new(peers::caps());
    let cases: &[(u16, usize)] = &[
        (0x0c14, 249), // hci_rp_read_local_name
        (0x0c23, 4),   // hci_rp_read_class_of_dev
        (0x0c38, 2),   // hci_rp_read_num_supported_iac
        (0x0c1b, 5),   // hci_rp_read_page_scan_activity
        (0x0c58, 2),   // hci_rp_read_inq_rsp_tx_power
        (0x0c0d, 5),   // hci_rp_read_stored_link_key
        (0x0c12, 3),   // hci_rp_delete_stored_link_key
        (0x201c, 9),   // hci_rp_le_read_supported_states
        (0x2007, 2),   // hci_rp_le_read_adv_tx_power
        (0x2023, 5),   // hci_rp_le_read_def_data_len
        (0x100c, 3),   // hci_rp_read_local_pairing_opts
        (0x2060, 7),   // hci_rp_le_read_buffer_size_v2
        (0x0c05, 1),
        (0x0c13, 1),
        (0x0c2f, 1), // Write Synchronous Flow Control Enable: the kernel sends it to a vhci R
    ];
    for &(op, len) in cases {
        r.input(&guest::command(op, &[0]));
        let mut got = None;
        while let Some(p) = r.next_packet() {
            if let Heard::Answer {
                opcode,
                status,
                returns,
            } = guest::heard(p[0], &p[1..])
                && opcode == op
            {
                got = Some((status, returns.len() + 1));
            }
        }
        assert_eq!(got, Some((0, len)), "{op:#06x}");
    }
    assert!(r.unknown.is_empty(), "{:?}", r.unknown);
    r.input(&guest::command(0x0c7f, &[]));
    r.input(&guest::command(0x2016, &[0x40, 0x00]));
    r.input(&guest::command(0x0402, &[]));
    r.input(&guest::command(0x0404, &[]));
    assert!(r.unknown.contains(&0x0c7f));
    assert!(!r.unknown.contains(&0x2016));
    assert!(!r.unknown.contains(&0x0402) && !r.unknown.contains(&0x0404));
    let answers: Vec<Heard> = std::iter::from_fn(|| r.next_packet())
        .map(|p| guest::heard(p[0], &p[1..]))
        .collect();
    assert!(answers.contains(&Heard::Answer {
        opcode: 0x2016,
        status: hci::UNKNOWN_CONNECTION,
        returns: vec![]
    }));
    for opcode in [0x0402, 0x0404] {
        assert!(answers.contains(&Heard::Answer {
            opcode,
            status: hci::COMMAND_DISALLOWED,
            returns: vec![]
        }));
    }
    assert!(!r.peer_sends(0x0040, &peers::report(0)));
    assert_eq!(r.held_on(0x0040), 0);
}

/// What a virtual machine's scan finds says what it is: the keyboard's advertisement fits a
/// legacy PDU's 31 bytes, each structure whole, and ends in its name; the headset answers
/// inquiries, takes a pairing and gives its name.
#[test]
fn the_named_peers_say_their_names() {
    let (le, classic) = peers::named();
    let [keyboard, moving] = le.as_slice() else {
        panic!("two LE peers");
    };
    assert!(moving.advertising && moving.connectable && moving.keyed);
    assert!(moving.data.len() <= 31 && moving.data.ends_with(mouse::NAME));
    assert!(keyboard.advertising && keyboard.connectable);
    assert!(keyboard.data.len() <= 31, "{} bytes", keyboard.data.len());
    let (mut rest, mut kinds) = (keyboard.data.as_slice(), vec![]);
    while let Some((&len, after)) = rest.split_first() {
        let (structure, next) = after.split_at(usize::from(len));
        kinds.push((structure[0], structure[1..].to_vec()));
        rest = next;
    }
    assert_eq!(kinds.len(), 4);
    assert_eq!(kinds[3], (0x09, peers::KEYBOARD_NAME.to_vec()));
    let [headset] = classic.as_slice() else {
        panic!("one classic peer");
    };
    assert!(headset.discoverable && headset.pairable && headset.connectable);
    assert_eq!(headset.eir()[2..18], *peers::HEADSET_NAME);
}

/// A tier-1 controller keeps its answers: the kernel's commands stay Unknown there, unrecorded.
#[test]
fn a_tier_1_radio_keeps_its_answers() {
    let mut r = Virt::new(crate::virt::Caps::default());
    r.input(&guest::command(0x0c14, &[]));
    let p = r.next_packet().unwrap();
    assert!(matches!(
        guest::heard(p[0], &p[1..]),
        Heard::Answer {
            opcode: 0x0c14,
            status: hci::UNKNOWN_COMMAND,
            ..
        }
    ));
    assert!(r.unknown.is_empty());
}
