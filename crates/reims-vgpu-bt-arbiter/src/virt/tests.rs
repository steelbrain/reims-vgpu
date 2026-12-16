use super::{Caps, Frame, Peer, Virt, rpa};
use crate::arbiter::Stack;
use crate::hci::{self, Command};
use crate::rig::{Rig, answers, returns};

const KEYBOARD: [u8; 6] = [0xa1, 0xa2, 0xa3, 0xa4, 0xa5, 0xc6];
const PHONE: [u8; 6] = [0xb1, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6];
const BEACON: [u8; 6] = [0xd1, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6];
const RANDOM: [u8; 6] = [0x01, 0x02, 0x03, 0x04, 0x05, 0xc6];
const IRK: [u8; 16] = [7; 16];

/// LE Extended Create Connection's parameters: one PHY, the rest the specification's typical.
fn ext_create(policy: u8, own: u8, kind: u8, peer: [u8; 6]) -> Vec<u8> {
    let mut p = vec![policy, own, kind];
    p.extend_from_slice(&peer);
    p.push(0x01);
    p.extend_from_slice(&[
        0x60, 0, 0x60, 0, 0x18, 0, 0x28, 0, 0, 0, 0x48, 0, 0, 0, 0, 0,
    ]);
    p
}

/// LE Create Connection's parameters.
fn legacy_create(policy: u8, own: u8, kind: u8, peer: [u8; 6]) -> Vec<u8> {
    let mut p = vec![0x60, 0, 0x60, 0, policy, kind];
    p.extend_from_slice(&peer);
    p.push(own);
    p.extend_from_slice(&[0x18, 0, 0x28, 0, 0, 0, 0x48, 0, 0, 0, 0, 0]);
    p
}

/// LE Set Extended Scan Parameters' for one PHY.
fn ext_scan_params(own: u8, policy: u8, active: bool) -> Vec<u8> {
    vec![own, policy, 0x01, u8::from(active), 0x60, 0, 0x30, 0]
}

/// LE Set Extended Advertising Parameters' for set `handle` with `properties` and `own`.
fn set_params(handle: u8, properties: u16, own: u8) -> Vec<u8> {
    let mut p = vec![handle];
    p.extend_from_slice(&properties.to_le_bytes());
    p.extend_from_slice(&[0xa0, 0, 0, 0xa0, 0, 0, 0x07, own, 0]);
    p.extend_from_slice(&[0; 6]);
    p.extend_from_slice(&[0, 0x7f, 1, 0, 1, 0, 0]);
    p
}

/// Sends R `opcode` with `params` past the arbiter, and takes R's answer: its status and return
/// parameters.
fn direct(r: &mut Virt, opcode: u16, params: &[u8]) -> Vec<u8> {
    let command = Command {
        opcode,
        params: params.to_vec(),
    };
    r.input(&command.h4());
    let mut answer = None;
    while let Some(p) = r.next_packet() {
        if answers(&p) == Some(opcode) {
            answer = Some(returns(&p));
        }
    }
    answer.unwrap_or_else(|| panic!("no answer to {opcode:#06x}"))
}

/// A rig whose host's LE event mask asks for every LE event.
fn rig(caps: Caps) -> Rig {
    let mut rig = Rig::new(caps);
    assert_eq!(rig.host(0x2001, &[0xff; 8]), vec![0]);
    rig
}

/// R answers its init reads from its capabilities, and a legacy-only R neither claims nor takes
/// the extended commands.
#[test]
fn virt_answers_its_init_reads_from_its_caps() {
    let mut rig = Rig::new(Caps::default());
    let caps = rig.r.caps();
    let mut want = vec![0];
    want.extend_from_slice(&caps.public);
    assert_eq!(rig.host(0x1009, &[]), want);
    assert_eq!(rig.a.claims().unwrap().le_buffers, [251, 0, 8]);
    assert_eq!(rig.r.commands.iter().filter(|&&c| c == 0x203b).count(), 1);
    assert_eq!(rig.a.claims().unwrap().sets, 4);
    assert_eq!(rig.host(0x200f, &[]), vec![0, 8]);
    assert_eq!(rig.host(0x2003, &[])[2] & 0x10, 0x10);
    let mut legacy = Rig::new(Caps {
        extended: false,
        ..Caps::default()
    });
    assert_eq!(legacy.host(0x2003, &[])[2] & 0x10, 0);
    let commands = legacy.host(0x1002, &[]);
    assert_eq!(commands[1 + 36] & 0xfe, 0);
    assert_eq!(commands[1 + 37], 0);
    assert_eq!(
        legacy.host(0x2036, &set_params(0, 1, 0)),
        vec![hci::UNKNOWN_COMMAND]
    );
    assert!(legacy.r.violations.is_empty(), "{:?}", legacy.r.violations);
}

/// R takes one pending create: a second gets Command Disallowed; a cancel ends the first with
/// Unknown Connection Identifier.
#[test]
fn virt_allows_one_pending_create() {
    let mut rig = rig(Caps::default());
    assert_eq!(rig.host(0x2043, &ext_create(0, 0, 0, KEYBOARD)), vec![0]);
    assert!(rig.r.creating());
    assert_eq!(
        rig.host(0x2043, &ext_create(0, 0, 0, PHONE)),
        vec![hci::COMMAND_DISALLOWED]
    );
    assert_eq!(rig.host(0x200e, &[]), vec![0]);
    assert!(!rig.r.creating());
    let le = rig.le_events(Stack::Host);
    assert_eq!(le.len(), 1);
    assert_eq!((le[0][0], le[0][1]), (0x29, hci::UNKNOWN_CONNECTION));
    assert_eq!(rig.host(0x200e, &[]), vec![hci::COMMAND_DISALLOWED]);
}

/// R refuses LE Set Random Address while scanning or initiating is on (a legacy-only R, which
/// takes the legacy commands after the arbiter's init).
#[test]
fn virt_refuses_the_random_address_while_scanning_or_initiating() {
    let mut rig = rig(Caps {
        extended: false,
        ..Caps::default()
    });
    assert_eq!(rig.host(0x2005, &RANDOM), vec![0]);
    assert_eq!(rig.host(0x200b, &[1, 0x60, 0, 0x30, 0, 0, 0]), vec![0]);
    assert_eq!(rig.host(0x200c, &[1, 0]), vec![0]);
    assert!(rig.r.scanning());
    assert_eq!(rig.host(0x2005, &RANDOM), vec![hci::COMMAND_DISALLOWED]);
    assert_eq!(rig.host(0x200c, &[0, 0]), vec![0]);
    assert_eq!(rig.host(0x200d, &legacy_create(0, 1, 0, KEYBOARD)), vec![0]);
    assert_eq!(rig.host(0x2005, &RANDOM), vec![hci::COMMAND_DISALLOWED]);
}

/// R refuses the accept list's writes while an operation uses it (a scan or legacy advertising
/// filtered by it), the resolving list's while resolution is on and R scans, and a write past
/// either list's size.
#[test]
fn virt_refuses_list_writes_while_in_use() {
    let mut r = Virt::new(Caps {
        accept_list: 1,
        ..Caps::default()
    });
    let disallowed = vec![hci::COMMAND_DISALLOWED];
    assert_eq!(direct(&mut r, 0x2011, &[0, 1, 2, 3, 4, 5, 6]), vec![0]);
    assert_eq!(direct(&mut r, 0x2011, &[0, 6, 5, 4, 3, 2, 1]), vec![0x07]);
    assert_eq!(
        direct(&mut r, 0x2041, &ext_scan_params(0, 1, false)),
        vec![0]
    );
    assert_eq!(direct(&mut r, 0x2042, &[1, 0, 0, 0, 0, 0]), vec![0]);
    assert_eq!(direct(&mut r, 0x2012, &[0, 1, 2, 3, 4, 5, 6]), disallowed);
    assert_eq!(direct(&mut r, 0x2042, &[0, 0, 0, 0, 0, 0]), vec![0]);
    let mut entry = vec![0];
    entry.extend_from_slice(&PHONE);
    entry.extend_from_slice(&[0; 16]);
    entry.extend_from_slice(&IRK);
    assert_eq!(direct(&mut r, 0x2027, &entry), vec![0]);
    assert_eq!(direct(&mut r, 0x2027, &entry), vec![0x12]);
    assert_eq!(direct(&mut r, 0x202d, &[1]), vec![0]);
    assert_eq!(direct(&mut r, 0x2042, &[1, 0, 0, 0, 0, 0]), vec![0]);
    assert_eq!(direct(&mut r, 0x2029, &[]), disallowed);
    assert_eq!(direct(&mut r, 0x202d, &[0]), disallowed);
    let mut legacy = Virt::new(Caps {
        extended: false,
        ..Caps::default()
    });
    let mut filtered = vec![0xa0, 0, 0xa0, 0, 0x00, 0, 0];
    filtered.extend_from_slice(&[0; 6]);
    filtered.extend_from_slice(&[0x07, 0x01]);
    assert_eq!(direct(&mut legacy, 0x2006, &filtered), vec![0]);
    assert_eq!(direct(&mut legacy, 0x200a, &[1]), vec![0]);
    assert_eq!(
        direct(&mut legacy, 0x2011, &[0, 1, 2, 3, 4, 5, 6]),
        disallowed
    );
    assert_eq!(direct(&mut legacy, 0x200a, &[0]), vec![0]);
    assert_eq!(direct(&mut legacy, 0x2011, &[0, 1, 2, 3, 4, 5, 6]), vec![0]);
    assert!(r.violations.is_empty() && legacy.violations.is_empty());
}

/// R never mixes the legacy and extended commands: the first family locks it until a reset.
/// A chip whose extended scanning or creation is broken takes the legacy scanning and creation
/// commands beside its extended advertising, and still no legacy advertising.
#[test]
fn virt_never_mixes_legacy_and_extended() {
    let mut r = Virt::new(Caps::default());
    let disallowed = vec![hci::COMMAND_DISALLOWED];
    let legacy_scan = [0, 0x60, 0, 0x30, 0, 0, 0];
    assert_eq!(direct(&mut r, 0x203b, &[]), vec![0, 4]);
    assert_eq!(direct(&mut r, 0x200b, &legacy_scan), disallowed);
    assert_eq!(
        direct(&mut r, 0x2041, &ext_scan_params(0, 0, false)),
        vec![0]
    );
    assert_eq!(direct(&mut r, hci::RESET, &[]), vec![0]);
    assert_eq!(direct(&mut r, 0x200b, &legacy_scan), vec![0]);
    assert_eq!(
        direct(&mut r, 0x2041, &ext_scan_params(0, 0, false)),
        disallowed
    );
    assert_eq!(direct(&mut r, 0x203b, &[]), disallowed);
    let mut quirky = Virt::new(Caps {
        legacy_in_extended: true,
        ..Caps::default()
    });
    assert_eq!(direct(&mut quirky, 0x203b, &[]), vec![0, 4]);
    assert_eq!(direct(&mut quirky, 0x200b, &legacy_scan), vec![0]);
    assert_eq!(direct(&mut quirky, 0x200c, &[1, 0]), vec![0]);
    assert_eq!(direct(&mut quirky, 0x200c, &[0, 0]), vec![0]);
    let create = legacy_create(0, 0, 0, KEYBOARD);
    assert_eq!(direct(&mut quirky, 0x200d, &create), vec![0]);
    assert_eq!(direct(&mut quirky, 0x2006, &[0; 15]), disallowed);
    assert!(r.violations.is_empty() && quirky.violations.is_empty());
}

/// A pending create connects once its peer advertises, with the initiator's address the own
/// address type asks for: R's public one, or a resolvable private address from the resolving
/// list's local IRK for that peer.
#[test]
fn virt_connects_a_create_to_a_present_peer_and_logs_its_initiator() {
    let mut rig = rig(Caps::default());
    assert_eq!(rig.host(0x2043, &ext_create(0, 0, 0, KEYBOARD)), vec![0]);
    rig.tick();
    assert!(rig.le_events(Stack::Host).is_empty(), "no peer yet");
    rig.r.air.peers.push(Peer::connectable(0, KEYBOARD));
    rig.tick();
    let le = rig.le_events(Stack::Host);
    assert_eq!(le.len(), 1);
    assert_eq!((le[0][0], le[0][1]), (0x29, 0));
    let handle = hci::handle_at(&le[0], 2);
    assert!(rig.r.links[&handle].central);
    let public = rig.r.caps().public;
    assert_eq!(
        rig.r.air.log.last(),
        Some(&Frame::Connect {
            initiator: public,
            peer: KEYBOARD
        })
    );
    // With resolution on and a local IRK for the peer, the initiator is that IRK's address.
    rig.r.air.peers.push(Peer::connectable(1, PHONE));
    let mut entry = vec![1];
    entry.extend_from_slice(&PHONE);
    entry.extend_from_slice(&[0; 16]);
    entry.extend_from_slice(&IRK);
    assert_eq!(rig.host(0x2027, &entry), vec![0]);
    assert_eq!(rig.host(0x202d, &[1]), vec![0]);
    assert_eq!(rig.host(0x2043, &ext_create(0, 2, 1, PHONE)), vec![0]);
    rig.tick();
    assert_eq!(
        rig.r.air.log.last(),
        Some(&Frame::Connect {
            initiator: rpa(&IRK),
            peer: PHONE
        })
    );
    assert_ne!(rpa(&IRK), public);
    assert_eq!(rig.r.own_address(2, 0, BEACON, None), public);
    assert_eq!(rig.r.own_address(3, 0, BEACON, Some(RANDOM)), RANDOM);
    assert!(rig.r.violations.is_empty(), "{:?}", rig.r.violations);
}

/// A scan reports each advertiser in the form of its commands' family, once while duplicates
/// are filtered, and an active scan's requests carry the scanner's own address.
#[test]
fn virt_reports_advertisers_once_when_filtering_duplicates() {
    let mut rig = rig(Caps::default());
    rig.r
        .air
        .peers
        .push(Peer::beacon(1, BEACON, &[0x02, 0x01, 0x04]));
    rig.r.air.peers.push(Peer::connectable(0, KEYBOARD));
    assert_eq!(rig.host(0x2041, &ext_scan_params(0, 0, true)), vec![0]);
    assert_eq!(rig.host(0x2042, &[1, 1, 0, 0, 0, 0]), vec![0]);
    rig.tick();
    rig.tick();
    let le = rig.le_events(Stack::Host);
    assert_eq!(le.len(), 2);
    assert!(le.iter().all(|e| e[0] == 0x0d));
    assert_eq!(&le[0][5..11], &BEACON);
    let public = rig.r.caps().public;
    assert!(
        rig.r
            .air
            .log
            .iter()
            .all(|f| *f == Frame::ScanRequest { address: public })
    );
    assert_eq!(rig.r.air.log.len(), 2);
    // Without the filter, each round reports again.
    assert_eq!(rig.host(0x2042, &[0, 0, 0, 0, 0, 0]), vec![0]);
    assert_eq!(rig.host(0x2042, &[1, 0, 0, 0, 0, 0]), vec![0]);
    rig.tick();
    rig.tick();
    assert_eq!(rig.le_events(Stack::Host).len(), 4);
}

/// A central's connection to an advertising set comes with the set's end: on a v1 controller
/// in either order, on v2 naming the set. The host's set 2 is R's set 0, its first, and the
/// host gets both events under its own handle.
#[test]
fn virt_sets_end_and_connect_in_either_order() {
    for (v2, terminated_first, want) in [
        (false, true, [0x12, 0x0a]),
        (false, false, [0x0a, 0x12]),
        (true, false, [0x29, 0x12]),
    ] {
        let mut rig = rig(Caps {
            v2,
            terminated_first,
            ..Caps::default()
        });
        assert_eq!(rig.host(0x2036, &set_params(2, 0x0001, 0)), vec![0, 0]);
        assert_eq!(rig.host(0x2039, &[1, 1, 2, 0, 0, 0]), vec![0]);
        let public = rig.r.caps().public;
        assert_eq!(
            rig.r.air.log,
            vec![Frame::Advert {
                set: Some(0),
                address: public
            }]
        );
        let handle = rig.r.central_connects(0, PHONE).unwrap();
        rig.settle();
        let le = rig.le_events(Stack::Host);
        assert_eq!(
            [le[0][0], le[1][0]],
            want,
            "v2 {v2}, terminated first {terminated_first}"
        );
        let terminated = le.iter().find(|e| e[0] == 0x12).unwrap();
        assert_eq!(terminated[2], 2);
        assert_eq!(hci::handle_at(terminated, 3), handle);
        if v2 {
            assert_eq!(le[0][31], 2, "v2 names the set");
        }
        assert!(rig.r.central_connects(0, PHONE).is_none(), "the set ended");
    }
}

/// R completes held ACL packets with Number Of Completed Packets, and sees data past its
/// buffers as a violation (a legacy-only R, whose legacy advertising the host takes). The data
/// goes to R straight, as the arbiter keeps the host to its share.
#[test]
fn virt_completes_held_acl_and_flags_past_its_buffers() {
    let mut rig = rig(Caps {
        extended: false,
        ..Caps::default()
    });
    assert_eq!(
        rig.host(
            0x2006,
            &[0xa0, 0, 0xa0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x07, 0]
        ),
        vec![0]
    );
    assert_eq!(rig.host(0x200a, &[1]), vec![0]);
    let handle = rig.r.central_connects_legacy(PHONE).unwrap();
    rig.settle();
    assert_eq!(rig.le_events(Stack::Host)[0][0], 0x01);
    let [lo, hi] = handle.to_le_bytes();
    for _ in 0..8 {
        rig.r.input(&[hci::ACL, lo, hi | 0x20, 1, 0, 0xaa]);
    }
    assert!(rig.r.violations.is_empty());
    rig.r.input(&[hci::ACL, lo, hi | 0x20, 1, 0, 0xaa]);
    assert_eq!(rig.r.violations.len(), 1);
    assert_eq!(rig.r.most_held, 9);
    rig.tick();
    let nocp: Vec<_> = rig
        .events(Stack::Host)
        .into_iter()
        .filter(|e| e.code == hci::NUMBER_OF_COMPLETED_PACKETS)
        .collect();
    assert_eq!(nocp.len(), 1);
    assert_eq!(nocp[0].params, vec![1, lo, hi, 9, 0]);
}

/// A link ends from either side with Disconnection Complete: the peer's at once, the host's
/// after its Command Status.
#[test]
fn virt_links_end_from_either_side() {
    let mut rig = rig(Caps::default());
    assert_eq!(rig.host(0x2036, &set_params(0, 0x0001, 0)), vec![0, 0]);
    assert_eq!(rig.host(0x2039, &[1, 1, 0, 0, 0, 0]), vec![0]);
    let first = rig.r.central_connects(0, PHONE).unwrap();
    assert_eq!(rig.host(0x2039, &[1, 1, 0, 0, 0, 0]), vec![0]);
    let second = rig.r.central_connects(0, KEYBOARD).unwrap();
    rig.settle();
    rig.events(Stack::Host);
    rig.r.peer_disconnects(first);
    rig.settle();
    let e = rig.events(Stack::Host);
    assert_eq!(e[0].code, hci::DISCONNECTION_COMPLETE);
    assert_eq!(hci::handle_at(&e[0].params, 1), first);
    let [lo, hi] = second.to_le_bytes();
    assert_eq!(rig.host(0x0406, &[lo, hi, 0x13]), vec![0]);
    assert!(rig.events(Stack::Host).is_empty());
    rig.tick();
    let e = rig.events(Stack::Host);
    assert_eq!(e[0].code, hci::DISCONNECTION_COMPLETE);
    assert_eq!(hci::handle_at(&e[0].params, 1), second);
    assert!(rig.r.links.is_empty());
    let rig2 = crate::rig::Rig::with(crate::arbiter::Config::default(), Caps::default());
    assert!(rig2.host.is_empty() && rig2.guest.is_empty());
}
