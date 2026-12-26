use super::{ENDED_FULL, EXT_CREATE_FAILED, HELD_FULL};
use crate::adv::{LEGACY, UNKNOWN_SET};
use crate::arbiter::{
    Config, End, NO_GUEST_BUFFERS, NO_GUEST_SET, NO_IDENTITY, PREEMPTED, PUBLIC_ADDRESS, Stack,
};
use crate::hci::{self, Event};
use crate::rig::{Rig, acl, count, ext_create, ext_scan, legacy_scan};
use crate::virt::{Caps, Frame, Peer};
use reims_vgpu_wireless::bluetooth::sharing;

/// The guest's identity: a static random address.
const GUEST: [u8; 6] = [0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0xcf];
/// Random addresses the stacks set.
const GUEST_RANDOM: [u8; 6] = [0x21, 0x22, 0x23, 0x24, 0x25, 0xe6];
const HOST_RANDOM: [u8; 6] = [0x31, 0x32, 0x33, 0x34, 0x35, 0xc7];
const HOST_RANDOM_2: [u8; 6] = [0x41, 0x42, 0x43, 0x44, 0x45, 0xc8];
/// Peers on the air.
const KEYBOARD: [u8; 6] = [0xa1, 0xa2, 0xa3, 0xa4, 0xa5, 0xc6];
const PHONE: [u8; 6] = [0xb1, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6];

/// The arbiter made with the guest's identity, over R with `caps`, its init ended.
fn with_identity(caps: Caps) -> Rig {
    let config = Config {
        guest_address: Some(GUEST),
        ..Config::default()
    };
    let mut rig = Rig::with(config, caps);
    rig.settle();
    rig
}

/// As [`with_identity`], with both stacks asking for every LE event.
fn rig(caps: Caps) -> Rig {
    let mut rig = with_identity(caps);
    assert_eq!(rig.host(0x2001, &[0xff; 8]), vec![0]);
    assert_eq!(rig.send(Stack::Guest, 0x2001, &[0xff; 8]), vec![0]);
    rig
}

/// As [`rig`], the guest one whose model named it as a guest that uses advertising sets.
fn rig_with_sets(caps: Caps) -> Rig {
    let mut rig = with_identity(caps);
    rig.a.attach_guest();
    rig.put(Stack::Guest, &sharing::hello(GUEST, true));
    assert_eq!(rig.host(0x2001, &[0xff; 8]), vec![0]);
    assert_eq!(rig.send(Stack::Guest, 0x2001, &[0xff; 8]), vec![0]);
    rig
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

/// LE Set Advertising Parameters' for connectable undirected advertising with `own`.
fn legacy_params(own: u8) -> Vec<u8> {
    let mut p = vec![0xa0, 0, 0xa0, 0, 0x00, own, 0];
    p.extend_from_slice(&[0; 6]);
    p.extend_from_slice(&[0x07, 0]);
    p
}

/// R1: the host's create waits at most a second behind the guest's. Then the guest's is
/// cancelled, the cancel's failed completion goes to neither stack, and the host's goes onto R
/// and connects; the guest's is made again after it, and connects once its peer comes. Each
/// stack gets its own completion and no other.
#[test]
fn r1_the_hosts_create_waits_at_most_a_second_behind_the_guests() {
    let mut rig = rig(Caps::default());
    let second = Config::default().preempt_ms;
    assert_eq!(second, 1000);
    let toward_phone = ext_create(0, 0, 0, PHONE);
    assert_eq!(rig.send(Stack::Guest, 0x2043, &toward_phone), vec![0]);
    assert!(rig.r.creating());
    // The host's create toward its keyboard has its status at once, and waits.
    assert_eq!(rig.host(0x2043, &ext_create(0, 0, 0, KEYBOARD)), vec![0]);
    assert_eq!(rig.a.deadline(), Some(second));
    rig.r.air.peers.push(Peer::connectable(0, KEYBOARD));
    rig.wait(second - 1);
    rig.tick();
    assert!(rig.le_events(Stack::Host).is_empty(), "still behind");
    let creates = count(&rig.r.commands, 0x2043) + 1;
    rig.wait(1);
    assert_eq!(count(&rig.r.commands, 0x200e), 1, "the guest's cancelled");
    assert_eq!(count(&rig.r.commands, 0x2043), creates, "the host's on R");
    assert_eq!(rig.a.deadline(), None);
    assert!(rig.le_events(Stack::Guest).is_empty(), "no completion");
    rig.tick();
    let host = rig.le_events(Stack::Host);
    assert_eq!(host.len(), 1, "{host:02x?}");
    assert_eq!((host[0][0], host[0][1]), (0x29, 0));
    // The guest's create is R's again, and connects once its peer comes.
    assert!(rig.r.creating());
    rig.r.air.peers.push(Peer::connectable(0, PHONE));
    rig.tick();
    let guest = rig.le_events(Stack::Guest);
    assert_eq!(guest.len(), 1, "{guest:02x?}");
    assert_eq!((guest[0][0], guest[0][1]), (0x29, 0));
    assert!(rig.le_events(Stack::Host).is_empty());
    assert_eq!(rig.a.count(PREEMPTED), 1);
    let handle = hci::handle_at(&guest[0], 2);
    assert_eq!(rig.a.owners.owner(handle), Stack::Guest);
    assert!(rig.r.violations.is_empty(), "{:?}", rig.r.violations);
}

/// A stack's cancel of its create that still waits for R ends it here, as R ends its own: a
/// Command Complete, then a failed completion, and R never sees it. A second create while one
/// waits is refused, as R refuses one; a cancel with none is refused too.
#[test]
fn a_create_still_waiting_is_cancelled_here() {
    let mut rig = rig(Caps::default());
    assert_eq!(rig.host(0x2043, &ext_create(0, 0, 0, KEYBOARD)), vec![0]);
    let toward_phone = ext_create(0, 0, 0, PHONE);
    assert_eq!(rig.send(Stack::Guest, 0x2043, &toward_phone), vec![0]);
    assert_eq!(
        rig.send(Stack::Guest, 0x2043, &toward_phone),
        vec![hci::COMMAND_DISALLOWED]
    );
    let creates = count(&rig.r.commands, 0x2043);
    assert_eq!(rig.send(Stack::Guest, 0x200e, &[]), vec![0]);
    let guest = rig.le_events(Stack::Guest);
    assert_eq!(guest.len(), 1);
    assert_eq!((guest[0][0], guest[0][1]), (0x29, hci::UNKNOWN_CONNECTION));
    assert_eq!(count(&rig.r.commands, 0x200e), 0, "R never saw it");
    // The host's create, which R has, R cancels.
    assert_eq!(rig.host(0x200e, &[]), vec![0]);
    assert_eq!(count(&rig.r.commands, 0x200e), 1);
    let host = rig.le_events(Stack::Host);
    assert_eq!((host[0][0], host[0][1]), (0x29, hci::UNKNOWN_CONNECTION));
    rig.tick();
    assert_eq!(count(&rig.r.commands, 0x2043), creates, "nothing waits");
    assert!(!rig.r.creating());
    assert_eq!(
        rig.send(Stack::Guest, 0x200e, &[]),
        vec![hci::COMMAND_DISALLOWED]
    );
}

/// The guest's create of a random own address type borrows R's random address: the host's scan
/// pauses, R takes the guest's
/// address and the create; the host's writes of its address and scan meanwhile are answered at
/// once and kept; once the create ends, R has the host's address and scan back.
#[test]
fn the_guests_create_borrows_rs_random_address() {
    let mut rig = rig(Caps::default());
    assert_eq!(rig.host(0x2005, &HOST_RANDOM), vec![0]);
    assert_eq!(rig.host(0x2041, &ext_scan(1, 0, true)), vec![0]);
    assert_eq!(rig.host(0x2042, &[1, 0, 0, 0, 0, 0]), vec![0]);
    assert!(rig.r.scanning());
    let toward_phone = ext_create(0, 1, 0, PHONE);
    assert_eq!(rig.send(Stack::Guest, 0x2043, &toward_phone), vec![0]);
    assert!(!rig.r.scanning(), "paused for the guest's address");
    assert!(rig.r.creating());
    let before = rig.r.commands.len();
    assert_eq!(rig.host(0x2005, &HOST_RANDOM_2), vec![0]);
    assert_eq!(rig.host(0x2042, &[1, 1, 0, 0, 0, 0]), vec![0]);
    assert_eq!(rig.r.commands.len(), before, "kept for the create's end");
    rig.r.air.peers.push(Peer::connectable(0, PHONE));
    rig.tick();
    let connect = Frame::Connect {
        initiator: GUEST,
        peer: PHONE,
    };
    assert!(rig.r.air.log.contains(&connect));
    assert_eq!(rig.le_events(Stack::Guest).len(), 1);
    assert_eq!(rig.r.commands[before..], [0x2005, 0x2042]);
    assert!(rig.r.scanning());
    rig.tick();
    let request = Frame::ScanRequest {
        address: HOST_RANDOM_2,
    };
    assert_eq!(rig.r.air.log.last(), Some(&request));
    assert!(rig.r.violations.is_empty(), "{:?}", rig.r.violations);
}

/// R2: R's peripheral connections go to the owner of the set they came on, under its handle,
/// and their handles are its: by the set LE Enhanced Connection Complete v2 names, and on v1
/// by the Advertising Set Terminated naming the connection, in either order R sends the two.
/// The other stack hears of none of them.
#[test]
fn r2_incoming_connections_go_to_their_sets_owner() {
    for (v2, terminated_first, want) in [
        (true, false, [0x29, 0x12]),
        (false, false, [0x0a, 0x12]),
        (false, true, [0x12, 0x0a]),
    ] {
        let mut rig = rig(Caps {
            v2,
            terminated_first,
            ..Caps::default()
        });
        let what = format!("v2 {v2}, terminated first {terminated_first}");
        // The host's set 0 is R's 0, and the guest's set 0 R's 1.
        assert_eq!(rig.host(0x2036, &set_params(0, 0x0001, 0)), vec![0, 0]);
        assert_eq!(rig.host(0x2039, &[1, 1, 0, 0, 0, 0]), vec![0]);
        let params = set_params(0, 0x0001, 0);
        assert_eq!(rig.send(Stack::Guest, 0x2036, &params), vec![0, 0]);
        let enable = [1, 1, 0, 0, 0, 0];
        assert_eq!(rig.send(Stack::Guest, 0x2039, &enable), vec![0]);
        let handle = rig.r.central_connects(1, PHONE).unwrap();
        rig.settle();
        assert!(rig.le_events(Stack::Host).is_empty(), "{what}");
        let guest = rig.le_events(Stack::Guest);
        let forms: Vec<u8> = guest.iter().map(|e| e[0]).collect();
        assert_eq!(forms, want, "{what}");
        let terminated = guest.iter().find(|e| e[0] == 0x12).unwrap();
        assert_eq!(terminated[2], 0, "the guest's own handle: {what}");
        assert_eq!(hci::handle_at(terminated, 3), handle);
        if v2 {
            assert_eq!(guest[0][31], 0, "v2 names the guest's set");
        }
        assert_eq!(rig.a.owners.owner(handle), Stack::Guest, "{what}");
        let host_link = rig.r.central_connects(0, KEYBOARD).unwrap();
        rig.settle();
        assert!(rig.le_events(Stack::Guest).is_empty(), "{what}");
        assert_eq!(rig.le_events(Stack::Host).len(), 2, "{what}");
        assert_eq!(rig.a.owners.owner(host_link), Stack::Host);
        assert!(rig.a.held.is_empty() && rig.a.ended_first.is_empty());
        assert!(rig.r.violations.is_empty(), "{:?}", rig.r.violations);
    }
}

/// R2: the guest's legacy advertising, carried on a set of its own, takes its connections: the
/// guest gets the completion in the legacy form its mask asks for, and no set's end, which
/// legacy advertising does not have.
#[test]
fn r2_the_guests_legacy_advertising_takes_its_connections() {
    let mut rig = with_identity(Caps::default());
    assert_eq!(rig.host(0x2001, &[0xff; 8]), vec![0]);
    assert_eq!(rig.send(Stack::Guest, 0x2006, &legacy_params(0)), vec![0]);
    assert_eq!(rig.send(Stack::Guest, 0x2008, &[3, 2, 1, 6]), vec![0]);
    assert_eq!(rig.send(Stack::Guest, 0x200a, &[1]), vec![0]);
    let r = rig.a.sets.get(Stack::Guest, LEGACY).unwrap();
    let handle = rig.r.central_connects(r, PHONE).unwrap();
    rig.settle();
    let guest = rig.le_events(Stack::Guest);
    assert_eq!(guest.len(), 1, "{guest:02x?}");
    assert_eq!(guest[0][0], 0x01);
    assert_eq!(hci::handle_at(&guest[0], 2), handle);
    assert!(rig.le_events(Stack::Host).is_empty());
    assert_eq!(rig.a.owners.owner(handle), Stack::Guest);
}

/// The advertising reports among `events` that name `address`, legacy or extended.
fn reports_of(events: Vec<Vec<u8>>, address: [u8; 6]) -> Vec<Vec<u8>> {
    let from = |e: &Vec<u8>| match e[0] {
        0x02 => e[4..10] == address,
        0x0d => e[5..11] == address,
        _ => false,
    };
    events.into_iter().filter(from).collect()
}

/// Two guests, each behind an arbiter and an adapter of its own, whose hosts advertise and scan
/// at the same time: what one advertises, the other's passive scan reports, byte for byte, with
/// the advertiser's random address and type of advertising. The data has the published form of
/// AirDrop's advertisement: flags, then the manufacturer's data of type 0x05, 18 bytes long. It
/// goes under the guest's next random address once the guest advertises again, and ends with
/// its advertising. The scan filters duplicates, as macOS's does, and goes by the legacy commands
/// or, of a guest that uses advertising sets, by the extended ones, each with its form of report.
#[test]
fn a_guest_hears_another_guests_airdrop_advertisement() {
    // The event mask macOS writes: subevents 1 to 5.
    let mask = [0x1f, 0, 0, 0, 0, 0, 0, 0];
    let mut airdrop = vec![0x02, 0x01, 0x1a, 0x17, 0xff, 0x4c, 0x00, 0x05, 0x12];
    airdrop.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0, 0x01]);
    airdrop.extend_from_slice(&[0x11, 0x12, 0x21, 0x22, 0x31, 0x32, 0x41, 0x42, 0x00]);
    let mut data = vec![u8::try_from(airdrop.len()).unwrap()];
    data.extend_from_slice(&airdrop);
    data.resize(32, 0);
    // Connectable undirected advertising, and not connectable.
    for (kind, extended) in [(0x00, false), (0x03, false), (0x00, true), (0x03, true)] {
        let mut sender = rig(Caps::default());
        let mut receiver = if extended {
            rig_with_sets(Caps::default())
        } else {
            rig(Caps::default())
        };
        for rig in [&mut sender, &mut receiver] {
            assert_eq!(rig.send(Stack::Guest, 0x2001, &mask), vec![0]);
            assert_eq!(rig.host(0x2036, &set_params(0, 0x0013, 0)), vec![0, 0]);
            assert_eq!(rig.host(0x2037, &[0, 3, 1, 3, 2, 1, 6]), vec![0]);
            assert_eq!(rig.host(0x2039, &[1, 1, 0, 0, 0, 0]), vec![0]);
            assert_eq!(rig.host(0x2041, &ext_scan(0, 0, true)), vec![0]);
            assert_eq!(rig.host(0x2042, &[1, 1, 0, 0, 0, 0]), vec![0]);
        }
        let (set, scan, enable, on): (u16, _, u16, &[u8]) = if extended {
            (0x2041, ext_scan(1, 0, false), 0x2042, &[1, 1, 0, 0, 0, 0])
        } else {
            (0x200b, legacy_scan(1, 0, false), 0x200c, &[1, 1])
        };
        assert_eq!(receiver.send(Stack::Guest, 0x2005, &HOST_RANDOM_2), vec![0]);
        assert_eq!(receiver.send(Stack::Guest, set, &scan), vec![0]);
        assert_eq!(receiver.send(Stack::Guest, enable, on), vec![0]);
        let mut params = legacy_params(1);
        params[4] = kind;
        assert_eq!(sender.send(Stack::Guest, 0x2006, &params), vec![0]);
        assert_eq!(sender.send(Stack::Guest, 0x2008, &data), vec![0]);
        for address in [GUEST_RANDOM, HOST_RANDOM] {
            assert_eq!(sender.send(Stack::Guest, 0x2005, &address), vec![0]);
            assert_eq!(sender.send(Stack::Guest, 0x200a, &[1]), vec![0]);
            receiver.r.air.peers = sender.r.on_air();
            assert_eq!(receiver.r.air.peers.len(), 2, "the host's and the guest's");
            receiver.tick();
            let mut report = if extended {
                // The legacy PDU's event type, the primary LE 1M PHY alone, no set, no power.
                let event_type = if kind == 0x00 { 0x13 } else { 0x10 };
                let mut report = vec![0x0d, 1, event_type, 0, 0x01];
                report.extend_from_slice(&address);
                report.extend_from_slice(&[1, 0, 0xff, 0x7f, 0xc4, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
                report
            } else {
                let mut report = vec![0x02, 1, kind, 0x01];
                report.extend_from_slice(&address);
                report
            };
            report.push(data[0]);
            report.extend_from_slice(&airdrop);
            if !extended {
                report.push(0xc4);
            }
            let guest = receiver.le_events(Stack::Guest);
            assert_eq!(reports_of(guest, address), vec![report]);
            let host = reports_of(receiver.le_events(Stack::Host), address);
            assert!(host[0].ends_with(&airdrop), "{host:02x?}");
            assert_eq!(sender.send(Stack::Guest, 0x200a, &[0]), vec![0]);
        }
        receiver.r.air.peers = sender.r.on_air();
        assert_eq!(receiver.r.air.peers.len(), 1, "the host's alone");
        for rig in [&sender, &receiver] {
            assert!(rig.r.violations.is_empty(), "{:?}", rig.r.violations);
        }
    }
}

/// R12: the guest's advertising never carries R's public address. Its random addresses naming
/// R's public one are refused, counted; its sets and its legacy advertising whose own address
/// type names the public address carry its identity; the host's keep R's public address. The
/// guest's create of that type goes under R's public address, which its host knows as its own.
#[test]
fn r12_the_guests_links_alone_go_under_rs_public_address() {
    let mut rig = rig(Caps::default());
    let public = rig.r.caps().public;
    assert_eq!(rig.send(Stack::Guest, 0x2005, &public), vec![0x12]);
    let params = set_params(1, 0x0001, 0);
    assert_eq!(rig.send(Stack::Guest, 0x2036, &params), vec![0, 0]);
    let mut named = vec![1];
    named.extend_from_slice(&public);
    assert_eq!(rig.send(Stack::Guest, 0x2035, &named), vec![0x12]);
    assert_eq!(rig.a.count(PUBLIC_ADDRESS), 2);
    let enable = [1, 1, 1, 0, 0, 0];
    assert_eq!(rig.send(Stack::Guest, 0x2039, &enable), vec![0]);
    assert_eq!(rig.send(Stack::Guest, 0x2006, &legacy_params(0)), vec![0]);
    assert_eq!(rig.send(Stack::Guest, 0x200a, &[1]), vec![0]);
    rig.r.air.peers.push(Peer::connectable(0, PHONE));
    let toward_phone = ext_create(0, 0, 0, PHONE);
    assert_eq!(rig.send(Stack::Guest, 0x2043, &toward_phone), vec![0]);
    rig.tick();
    assert_eq!(rig.le_events(Stack::Guest).len(), 1);
    assert_eq!(rig.host(0x2036, &set_params(0, 0x0001, 0)), vec![0, 0]);
    assert_eq!(rig.host(0x2039, &[1, 1, 0, 0, 0, 0]), vec![0]);
    let log = vec![
        Frame::Advert {
            set: Some(0),
            address: GUEST,
        },
        Frame::Advert {
            set: Some(1),
            address: GUEST,
        },
        Frame::Connect {
            initiator: public,
            peer: PHONE,
        },
        Frame::Advert {
            set: Some(2),
            address: public,
        },
    ];
    assert_eq!(rig.r.air.log, log);
    assert!(rig.r.violations.is_empty(), "{:?}", rig.r.violations);
}

/// R has one preference of its links' radio for all to come, the host's: the guest's is taken, and R
/// is not told of it.
#[test]
fn the_guests_default_phy_never_reaches_r() {
    let mut rig = rig(Caps {
        kernel: true,
        ..Caps::default()
    });
    assert_eq!(rig.send(Stack::Guest, 0x2031, &[0, 2, 2]), vec![0]);
    assert!(!rig.r.commands.contains(&0x2031));
    assert_eq!(rig.host(0x2031, &[0, 1, 1]), vec![0]);
    assert!(rig.r.commands.contains(&0x2031));
}

/// macOS names its random address once, by LE Set Random Address, and gives its advertising
/// sets none. Its set goes on the air under that address all the same: this is AirDrop's round
/// as macOS sends it, data for a set it never made among it, answered as a radio answers it.
#[test]
fn a_guests_set_without_an_address_goes_under_the_guests_random_one() {
    let mut rig = rig_with_sets(Caps::default());
    assert_eq!(rig.send(Stack::Guest, 0x2005, &GUEST_RANDOM), vec![0]);
    let params = [
        0x02, 0x10, 0, 0x30, 0, 0, 0x30, 0, 0, 0x07, 0x01, 0, 0, 0, 0, 0, 0, 0, 0, 0x7f, 1, 0, 2,
        2, 0,
    ];
    let mut data = vec![0x02, 0x03, 0x01, 0x1b, 0x02, 0x01, 0x1a, 0x17, 0xff];
    data.resize(4 + 0x1b, 0);
    let on = [1, 1, 2, 0, 0, 0];
    let advert = Frame::Advert {
        set: Some(0),
        address: GUEST_RANDOM,
    };
    for round in 1..=2 {
        assert_eq!(rig.send(Stack::Guest, 0x2036, &params), vec![0, 0]);
        assert_eq!(rig.send(Stack::Guest, 0x2037, &data), vec![0]);
        assert_eq!(rig.send(Stack::Guest, 0x2039, &on), vec![0]);
        assert_eq!(rig.r.air.log, vec![advert.clone(); round]);
        assert_eq!(rig.send(Stack::Guest, 0x2039, &[0, 0]), vec![0]);
        let unmade = [0, 3, 1, 3, 2, 0x0a, 0];
        assert_eq!(rig.send(Stack::Guest, 0x2037, &unmade), vec![UNKNOWN_SET]);
    }
    assert!(rig.r.violations.is_empty(), "{:?}", rig.r.violations);
}

/// A set the guest gave an address keeps it; one with neither that nor the guest's random
/// address is refused by R, as a guest's own radio refuses it; and one that went under the
/// guest's identity takes the guest's random address with a random own address type.
#[test]
fn a_guests_set_keeps_the_address_the_guest_gave_it() {
    let mut rig = rig_with_sets(Caps::default());
    let on = [1, 1, 1, 0, 0, 0];
    let random = set_params(1, 0x0010, 1);
    assert_eq!(rig.send(Stack::Guest, 0x2036, &random), vec![0, 0]);
    assert_eq!(rig.send(Stack::Guest, 0x2039, &on), vec![0x12]);
    assert_eq!(rig.send(Stack::Guest, 0x2005, &GUEST_RANDOM), vec![0]);
    let mut own = vec![1];
    own.extend_from_slice(&PHONE);
    assert_eq!(rig.send(Stack::Guest, 0x2035, &own), vec![0]);
    assert_eq!(rig.send(Stack::Guest, 0x2039, &on), vec![0]);
    assert_eq!(rig.send(Stack::Guest, 0x2039, &[0, 0]), vec![0]);
    for own_type in [0, 1] {
        let params = set_params(1, 0x0010, own_type);
        assert_eq!(rig.send(Stack::Guest, 0x2036, &params), vec![0, 0]);
        assert_eq!(rig.send(Stack::Guest, 0x2039, &on), vec![0]);
        assert_eq!(rig.send(Stack::Guest, 0x2039, &[0, 0]), vec![0]);
    }
    let sent = [PHONE, GUEST, GUEST_RANDOM].map(|address| Frame::Advert {
        set: Some(0),
        address,
    });
    assert_eq!(rig.r.air.log, sent.to_vec());
}

/// Parameters R refuses change nothing of a set: here those of a random own address type for one
/// that is on the air under the guest's identity, which it keeps at its next enable.
#[test]
fn a_guests_set_keeps_its_address_where_r_refuses_its_parameters() {
    let mut rig = rig_with_sets(Caps::default());
    let on = [1, 1, 1, 0, 0, 0];
    assert_eq!(rig.send(Stack::Guest, 0x2005, &GUEST_RANDOM), vec![0]);
    let public = set_params(1, 0x0010, 0);
    assert_eq!(rig.send(Stack::Guest, 0x2036, &public), vec![0, 0]);
    assert_eq!(rig.send(Stack::Guest, 0x2039, &on), vec![0]);
    let random = set_params(1, 0x0010, 1);
    let refused = rig.send(Stack::Guest, 0x2036, &random);
    assert_eq!(refused[0], hci::COMMAND_DISALLOWED);
    assert_eq!(rig.send(Stack::Guest, 0x2039, &[0, 0]), vec![0]);
    assert_eq!(rig.send(Stack::Guest, 0x2039, &on), vec![0]);
    let advert = Frame::Advert {
        set: Some(0),
        address: GUEST,
    };
    assert_eq!(rig.r.air.log, vec![advert; 2]);
}

/// A guest its model did not name as one that uses advertising sets has the LE it had before there
/// were such guests: its LE event mask holds, and R alone answers for a set with no address. So has
/// the next guest after one that was named.
#[test]
fn a_guest_not_named_gets_no_more_than_its_mask_asks_for() {
    let mut rig = rig_with_sets(Caps::default());
    rig.a.detach_guest();
    rig.settle();
    rig.a.attach_guest();
    rig.put(Stack::Guest, &sharing::hello(GUEST, false));
    let features = rig.send(Stack::Guest, 0x2003, &[]);
    assert_eq!(features[2] & 0x10, 0);
    let mask = [0x1f, 0, 0, 0, 0, 0, 0, 0];
    assert_eq!(rig.send(Stack::Guest, 0x2001, &mask), vec![0]);
    assert_eq!(rig.send(Stack::Guest, 0x2005, &GUEST_RANDOM), vec![0]);
    let random = set_params(1, 0x0010, 1);
    assert_eq!(rig.send(Stack::Guest, 0x2036, &random), vec![0, 0]);
    let on = [1, 1, 1, 0, 0, 0];
    assert_eq!(rig.send(Stack::Guest, 0x2039, &on), vec![0x12]);
    let scan = ext_scan(1, 0, false);
    assert_eq!(rig.send(Stack::Guest, 0x2041, &scan), vec![0]);
    let scans = [1, 0, 0, 0, 0, 0];
    assert_eq!(rig.send(Stack::Guest, 0x2042, &scans), vec![0]);
    rig.r.air.peers.push(Peer::connectable(0, PHONE));
    rig.tick();
    let heard = rig.le_events(Stack::Guest);
    assert!(heard.is_empty(), "{heard:02x?}");
}

/// An LE pairing's check values are made from the central's address as its own host knows it.
/// So the guest's create of the public own address type, or of a private one resolved to it,
/// connects under the address the guest reads as its own, and R's random address stays the
/// host's.
#[test]
fn the_guests_link_goes_under_the_address_the_guest_reads() {
    for own in [0, 2] {
        let mut rig = rig(Caps::default());
        let read = rig.send(Stack::Guest, 0x1009, &[]);
        assert_eq!(read[0], 0);
        rig.r.air.peers.push(Peer::connectable(1, PHONE));
        let addresses = count(&rig.r.commands, 0x2005);
        let toward_phone = ext_create(0, own, 1, PHONE);
        assert_eq!(rig.send(Stack::Guest, 0x2043, &toward_phone), vec![0]);
        rig.tick();
        let connects = rig.r.air.log.clone();
        let connect = Frame::Connect {
            initiator: read[1..].try_into().unwrap(),
            peer: PHONE,
        };
        assert_eq!(connects, vec![connect], "own address type {own}");
        assert_eq!(count(&rig.r.commands, 0x2005), addresses);
        assert!(rig.r.violations.is_empty(), "{:?}", rig.r.violations);
    }
}

/// The guest's create to a peer the host is linked to makes no second link and leaves the
/// host's as it is: the peer does not advertise, so the create waits until the guest cancels
/// it, and the host hears of none of it.
#[test]
fn the_guests_create_to_the_hosts_peer_leaves_the_hosts_link() {
    let mut rig = rig(Caps::default());
    rig.r.air.peers.push(Peer::connectable(0, KEYBOARD));
    let toward_keyboard = ext_create(0, 0, 0, KEYBOARD);
    assert_eq!(rig.host(0x2043, &toward_keyboard), vec![0]);
    rig.tick();
    let host = rig.le_events(Stack::Host);
    assert_eq!((host.len(), host[0][1]), (1, 0), "{host:02x?}");
    let handle = hci::handle_at(&host[0], 2);
    rig.r.air.peers[0].advertising = false;
    assert_eq!(rig.send(Stack::Guest, 0x2043, &toward_keyboard), vec![0]);
    rig.tick();
    assert!(rig.le_events(Stack::Guest).is_empty());
    assert_eq!(rig.send(Stack::Guest, 0x200e, &[]), vec![0]);
    let guest = rig.le_events(Stack::Guest);
    assert_eq!((guest.len(), guest[0][1]), (1, hci::UNKNOWN_CONNECTION));
    assert_eq!(rig.a.owners.owner(handle), Stack::Host);
    assert!(rig.le_events(Stack::Host).is_empty());
    assert!(rig.r.violations.is_empty(), "{:?}", rig.r.violations);
}

/// Without the guest's identity, its advertising that would carry an address of its under the
/// public or a private own address type, and its create under a random address it has not set,
/// are refused with Command Disallowed and counted, and make no set; those under its own
/// random address go.
#[test]
fn without_an_identity_the_guest_goes_only_under_its_random_address() {
    let mut rig = Rig::new(Caps::default());
    rig.settle();
    let refused = vec![hci::COMMAND_DISALLOWED];
    let public_set = set_params(0, 0x0001, 0);
    assert_eq!(rig.send(Stack::Guest, 0x2036, &public_set), refused);
    let random_create = ext_create(0, 1, 0, PHONE);
    assert_eq!(rig.send(Stack::Guest, 0x2043, &random_create), refused);
    assert_eq!(rig.send(Stack::Guest, 0x2006, &legacy_params(0)), refused);
    assert_eq!(rig.a.count(NO_IDENTITY), 3);
    assert!(rig.a.sets.is_empty(), "no set was made");
    let random_set = set_params(0, 0x0001, 1);
    assert_eq!(rig.send(Stack::Guest, 0x2036, &random_set), vec![0, 0]);
    assert_eq!(rig.send(Stack::Guest, 0x2005, &GUEST_RANDOM), vec![0]);
    assert_eq!(rig.send(Stack::Guest, 0x2043, &random_create), vec![0]);
    assert!(rig.r.creating());
}

/// On R with one advertising set, the host's, the guest's advertising is refused with Command
/// Disallowed under a kind of its own; the host's set goes.
#[test]
fn a_one_set_r_keeps_its_set_for_the_host() {
    let mut rig = rig(Caps {
        sets: 1,
        ..Caps::default()
    });
    for op in [0x2006_u16, 0x2036, 0x200a] {
        let got = rig.send(Stack::Guest, op, &[0]);
        assert_eq!(got, vec![hci::COMMAND_DISALLOWED], "{op:#06x}");
    }
    assert_eq!(rig.a.count(NO_GUEST_SET), 3);
    assert_eq!(rig.host(0x2036, &set_params(0, 0x0001, 0)), vec![0, 0]);
}

/// A stack's Clear removes its own sets alone, refused while R advertises on one of them, as R
/// refuses its own Clear; the other stack's set stays, advertising, and R's own Clear never
/// goes.
#[test]
fn each_stacks_clear_removes_its_own_sets_alone() {
    let mut rig = rig(Caps::default());
    assert_eq!(rig.host(0x2036, &set_params(0, 0x0001, 0)), vec![0, 0]);
    assert_eq!(rig.host(0x2039, &[1, 1, 0, 0, 0, 0]), vec![0]);
    for h in [0, 1] {
        let params = set_params(h, 0x0001, 0);
        assert_eq!(rig.send(Stack::Guest, 0x2036, &params), vec![0, 0]);
    }
    let enable = [1, 1, 1, 0, 0, 0];
    assert_eq!(rig.send(Stack::Guest, 0x2039, &enable), vec![0]);
    let refused = vec![hci::COMMAND_DISALLOWED];
    assert_eq!(rig.send(Stack::Guest, 0x203d, &[]), refused);
    assert_eq!(rig.send(Stack::Guest, 0x2039, &[0, 0]), vec![0]);
    assert_eq!(rig.send(Stack::Guest, 0x203d, &[]), vec![0]);
    assert!(rig.a.sets.of(Stack::Guest).is_empty());
    assert_eq!(rig.a.sets.of(Stack::Host), vec![(0, 0)]);
    assert!(rig.a.sets.enabled(0), "the host's set advertises on");
    assert_eq!(count(&rig.r.commands, 0x203d), 0);
    assert_eq!(count(&rig.r.commands, 0x203c), 2);
    let params = set_params(5, 0x0001, 0);
    assert_eq!(rig.send(Stack::Guest, 0x2036, &params), vec![0, 0]);
    assert_eq!(rig.a.sets.get(Stack::Guest, 5), Some(1), "R's free set");
    assert!(rig.r.violations.is_empty(), "{:?}", rig.r.violations);
}

/// Each stack gets R's LE events as its own LE event mask asks: R's mask is both stacks', the
/// extended reports and Advertising Set Terminated; a connection's completion comes in each stack's
/// form, and an event its mask leaves out does not come.
#[test]
fn each_stack_gets_le_events_as_its_mask_asks() {
    let mut rig = with_identity(Caps::default());
    let enhanced = 0x1f_u64 | (1 << 9);
    assert_eq!(rig.host(0x2001, &enhanced.to_le_bytes()), vec![0]);
    assert_eq!(rig.a.real_mask, enhanced | (1 << 12) | (1 << 17));
    rig.r.air.peers.push(Peer::connectable(0, KEYBOARD));
    rig.r.air.peers.push(Peer::connectable(0, PHONE));
    assert_eq!(rig.host(0x2043, &ext_create(0, 0, 0, KEYBOARD)), vec![0]);
    rig.tick();
    let toward_phone = ext_create(0, 0, 0, PHONE);
    assert_eq!(rig.send(Stack::Guest, 0x2043, &toward_phone), vec![0]);
    rig.tick();
    let host = rig.le_events(Stack::Host);
    assert_eq!((host.len(), host[0][0], host[0].len()), (1, 0x0a, 31));
    let guest = rig.le_events(Stack::Guest);
    assert_eq!((guest.len(), guest[0][0], guest[0].len()), (1, 0x01, 19));
    // Data Length Change on the guest's link: bit 6, in no mask yet.
    let [lo, hi] = hci::handle_at(&guest[0], 2).to_le_bytes();
    let change = Event {
        code: hci::LE_META,
        params: vec![0x07, lo, hi, 0xfb, 0, 0x48, 0x08, 0xfb, 0, 0x48, 0x08],
    };
    rig.a.input(End::Real, &change.h4());
    rig.settle();
    assert!(rig.le_events(Stack::Guest).is_empty());
    assert!(rig.le_events(Stack::Host).is_empty());
    let with_change = (0x1f_u64 | (1 << 6)).to_le_bytes();
    assert_eq!(rig.send(Stack::Guest, 0x2001, &with_change), vec![0]);
    rig.a.input(End::Real, &change.h4());
    rig.settle();
    assert_eq!(rig.le_events(Stack::Guest), vec![change.params]);
}

/// The peripheral completions held for their set's end are at most R's sets: past them, one
/// goes to the host at once, counted. The set's ends kept for a completion still to come are as
/// many: past them, one is not kept, counted.
#[test]
fn held_completions_and_ends_past_rs_sets_are_not_kept() {
    let mut rig = rig(Caps {
        sets: 2,
        ..Caps::default()
    });
    for handle in 0x40_u16..0x43 {
        let [lo, hi] = handle.to_le_bytes();
        let mut params = vec![0x0a, 0, lo, hi, 0x01, 0];
        params.resize(31, 0);
        let completion = Event {
            code: hci::LE_META,
            params,
        };
        rig.a.input(End::Real, &completion.h4());
    }
    rig.settle();
    assert_eq!(rig.a.held.len(), 2);
    assert_eq!(rig.a.count(HELD_FULL), 1);
    assert_eq!(rig.le_events(Stack::Host).len(), 1);
    assert_eq!(rig.host(0x2036, &set_params(0, 0x0001, 0)), vec![0, 0]);
    for handle in 0x50_u16..0x53 {
        let [lo, hi] = handle.to_le_bytes();
        let ended = Event {
            code: hci::LE_META,
            params: vec![0x12, 0, 0, lo, hi, 0],
        };
        rig.a.input(End::Real, &ended.h4());
    }
    rig.settle();
    assert_eq!(rig.a.ended_first.len(), 2);
    assert_eq!(rig.a.count(ENDED_FULL), 1);
    assert_eq!(rig.le_events(Stack::Host).len(), 3, "each end the host's");
}

/// A stack's plans are bounded: a plan past the room left is refused whole with Command
/// Disallowed, counted, and keeps no set it would have made; a create past it ends in a
/// failed completion.
#[test]
fn a_plan_past_its_steps_room_is_refused_whole() {
    let config = Config {
        guest_address: Some(GUEST),
        script_steps: 1,
        ..Config::default()
    };
    let mut rig = Rig::with(config, Caps::default());
    rig.settle();
    // The guest's set with own type public takes two steps: its parameters and its address.
    let public_set = set_params(0, 0x0001, 0);
    let got = rig.send(Stack::Guest, 0x2036, &public_set);
    assert_eq!(got, vec![hci::COMMAND_DISALLOWED]);
    assert!(rig.a.sets.is_empty());
    assert_eq!(
        rig.a.count("a plan of G's past its steps' room, refused"),
        1
    );
    let random_set = set_params(0, 0x0001, 1);
    assert_eq!(rig.send(Stack::Guest, 0x2036, &random_set), vec![0, 0]);
    // A create's two steps, the guest's address and the create, do not fit either.
    assert_eq!(rig.send(Stack::Guest, 0x2005, &GUEST_RANDOM), vec![0]);
    let random_create = ext_create(0, 1, 0, PHONE);
    assert_eq!(rig.send(Stack::Guest, 0x2043, &random_create), vec![0]);
    let guest = rig.le_events(Stack::Guest);
    assert_eq!(guest.len(), 1);
    assert_eq!((guest[0][0], guest[0][1]), (0x01, hci::COMMAND_DISALLOWED));
    assert!(!rig.r.creating());
}

/// The arbiter's own steps are bounded: past them, a step is dropped and counted, but for a
/// hold's end, which is done at once. Here, with room for one, R's scan is not made again after
/// the guest's create (its three steps dropped); the host's address is put back.
#[test]
fn an_own_step_past_its_room_is_dropped() {
    let config = Config {
        guest_address: Some(GUEST),
        own_steps: 1,
        ..Config::default()
    };
    let mut rig = Rig::with(config, Caps::default());
    rig.settle();
    assert_eq!(rig.host(0x2005, &HOST_RANDOM), vec![0]);
    assert_eq!(rig.host(0x2041, &ext_scan(1, 0, false)), vec![0]);
    assert_eq!(rig.host(0x2042, &[1, 0, 0, 0, 0, 0]), vec![0]);
    let toward_phone = ext_create(0, 1, 0, PHONE);
    assert_eq!(rig.send(Stack::Guest, 0x2043, &toward_phone), vec![0]);
    assert_eq!(rig.send(Stack::Guest, 0x200e, &[]), vec![0]);
    let dropped = "a step of the arbiter's own past its room, dropped";
    assert_eq!(rig.a.count(dropped), 3);
    assert_eq!(rig.r.commands.last(), Some(&0x2005));
    assert!(!rig.r.scanning());
}

/// Where R fails LE Extended Create Connection as unknown, as some chips do that claim it, the
/// create waits again and goes as LE Create Connection, as every create after it does: the
/// stack sees only its create connect.
#[test]
fn creates_go_as_legacy_ones_where_rs_extended_create_fails() {
    let mut rig = rig(Caps {
        unimplemented: &[0x2043],
        legacy_in_extended: true,
        ..Caps::default()
    });
    rig.r.air.peers.push(Peer::connectable(0, KEYBOARD));
    assert_eq!(rig.host(0x2043, &ext_create(0, 0, 0, KEYBOARD)), vec![0]);
    assert_eq!(count(&rig.r.commands, 0x2043), 1);
    assert_eq!(count(&rig.r.commands, 0x200d), 1);
    assert_eq!(rig.a.count(EXT_CREATE_FAILED), 1);
    rig.tick();
    let host = rig.le_events(Stack::Host);
    assert_eq!(host.len(), 1, "{host:02x?}");
    assert_eq!((host[0][0], host[0][1]), (0x29, 0));
    let toward_phone = ext_create(0, 0, 0, PHONE);
    assert_eq!(rig.send(Stack::Guest, 0x2043, &toward_phone), vec![0]);
    assert_eq!(count(&rig.r.commands, 0x2043), 1, "no second try");
    assert_eq!(count(&rig.r.commands, 0x200d), 2);
    rig.r.air.peers.push(Peer::connectable(0, PHONE));
    rig.tick();
    let guest = rig.le_events(Stack::Guest);
    assert_eq!(guest.len(), 1, "{guest:02x?}");
    assert_eq!((guest[0][0], guest[0][1]), (0x29, 0));
    assert_eq!(rig.a.count(EXT_CREATE_FAILED), 1);
    assert!(rig.r.violations.is_empty(), "{:?}", rig.r.violations);
}

/// The handles and counts of the Number Of Completed Packets events `stack` received, in order.
fn completions(rig: &mut Rig, stack: Stack) -> Vec<(u16, u16)> {
    let mut out = Vec::new();
    for e in rig.events(stack) {
        if e.code == hci::NUMBER_OF_COMPLETED_PACKETS {
            for c in e.params[1..].chunks(4) {
                out.push((hci::handle_at(c, 0), hci::u16_at(c, 2)));
            }
        }
    }
    out
}

/// A rig over R with `caps` whose host has a link to its keyboard and whose guest has one to
/// its phone, with their handles.
fn linked(caps: Caps) -> (Rig, u16, u16) {
    let mut rig = rig(caps);
    rig.r.air.peers.push(Peer::connectable(0, KEYBOARD));
    rig.r.air.peers.push(Peer::connectable(0, PHONE));
    let toward_keyboard = ext_create(0, 0, 0, KEYBOARD);
    assert_eq!(rig.host(0x2043, &toward_keyboard), vec![0]);
    rig.tick();
    let host = rig.le_events(Stack::Host);
    assert_eq!((host[0][0], host[0][1]), (0x29, 0), "{host:02x?}");
    let toward_phone = ext_create(0, 0, 0, PHONE);
    assert_eq!(rig.send(Stack::Guest, 0x2043, &toward_phone), vec![0]);
    rig.tick();
    let guest = rig.le_events(Stack::Guest);
    assert_eq!((guest[0][0], guest[0][1]), (0x29, 0), "{guest:02x?}");
    let (h, g) = (hci::handle_at(&host[0], 2), hci::handle_at(&guest[0], 2));
    (rig, h, g)
}

/// R3: both stacks flood ACL data on their links. Each is told half of R's LE buffers, R never
/// holds more than it has, each stack's packets past its share never reach R, and each stack's
/// completions are its own handle's and give its room back.
#[test]
fn r3_both_stacks_flood_acl_and_r_never_holds_more_than_its_buffers() {
    let (mut rig, host, guest) = linked(Caps::default());
    assert_eq!(rig.host(0x2002, &[]), vec![0, 251, 0, 4]);
    assert_eq!(rig.send(Stack::Guest, 0x2002, &[]), vec![0, 251, 0, 4]);
    for _ in 0..10 {
        rig.put(Stack::Host, &acl(host, &[1, 2, 3]));
        rig.put(Stack::Guest, &acl(guest, &[4, 5]));
    }
    assert_eq!(rig.r.most_held, 8);
    let past_h = "ACL data from H past its share of R's buffers, dropped";
    let past_g = "ACL data from G past its share of R's buffers, dropped";
    assert_eq!((rig.a.count(past_h), rig.a.count(past_g)), (6, 6));
    rig.tick();
    assert_eq!(completions(&mut rig, Stack::Host), vec![(host, 4)]);
    assert_eq!(completions(&mut rig, Stack::Guest), vec![(guest, 4)]);
    for _ in 0..4 {
        rig.put(Stack::Host, &acl(host, &[1]));
        rig.put(Stack::Guest, &acl(guest, &[2]));
    }
    assert_eq!((rig.a.count(past_h), rig.a.count(past_g)), (6, 6));
    assert_eq!(rig.r.most_held, 8);
    assert!(rig.r.violations.is_empty(), "{:?}", rig.r.violations);
}

/// R3 where R's LE shares its BR/EDR pool of eight packets: the host is told five of them and R's
/// LE answer, the guest two and one as LE's own, never an LE pool of none, which macOS sends
/// nothing by. R never holds more than eight, and each stack's completions are its own. Of R's
/// one SCO packet, the host is told it and the guest none.
#[test]
fn r3_on_a_shared_pool_the_guest_gets_three_packets_one_of_them_les() {
    let caps = Caps {
        le_buffers: (0, 0),
        ..Caps::default()
    };
    let (mut rig, host, guest) = linked(caps);
    assert_eq!(rig.host(0x2002, &[]), vec![0, 0, 0, 0]);
    assert_eq!(rig.send(Stack::Guest, 0x2002, &[]), vec![0, 251, 0, 1]);
    assert_eq!(rig.host(0x1005, &[]), vec![0, 0xfd, 0x03, 64, 5, 0, 1, 0]);
    let told = rig.send(Stack::Guest, 0x1005, &[]);
    assert_eq!(told, vec![0, 0xfd, 0x03, 64, 2, 0, 0, 0]);
    for _ in 0..10 {
        rig.put(Stack::Host, &acl(host, &[1, 2, 3]));
        rig.put(Stack::Guest, &acl(guest, &[4, 5]));
    }
    assert_eq!(rig.r.most_held, 8);
    let past_h = "ACL data from H past its share of R's buffers, dropped";
    let past_g = "ACL data from G past its share of R's buffers, dropped";
    assert_eq!((rig.a.count(past_h), rig.a.count(past_g)), (5, 7));
    rig.tick();
    assert_eq!(completions(&mut rig, Stack::Host), vec![(host, 5)]);
    assert_eq!(completions(&mut rig, Stack::Guest), vec![(guest, 3)]);
    assert!(rig.r.violations.is_empty(), "{:?}", rig.r.violations);
}

/// A guest share of none (R's LE pool holds one packet) is a typed refusal: the guest's
/// creates and connectable advertising are refused with Command Disallowed and counted, and
/// never reach R; its scannable advertising goes on, and the host keeps R's one packet.
#[test]
fn a_guest_without_buffers_is_refused_its_links() {
    let caps = Caps {
        le_buffers: (251, 1),
        ..Caps::default()
    };
    let mut rig = rig(caps);
    assert_eq!(rig.send(Stack::Guest, 0x2002, &[]), vec![0, 251, 0, 0]);
    assert_eq!(rig.host(0x2002, &[]), vec![0, 251, 0, 1]);
    let before = rig.r.commands.len();
    let toward_phone = ext_create(0, 0, 0, PHONE);
    let refused = rig.send(Stack::Guest, 0x2043, &toward_phone);
    assert_eq!(refused[0], hci::COMMAND_DISALLOWED);
    let connectable = rig.send(Stack::Guest, 0x2036, &set_params(0, 0x0013, 0));
    assert_eq!(connectable[0], hci::COMMAND_DISALLOWED);
    let legacy = rig.send(Stack::Guest, 0x2006, &legacy_params(0));
    assert_eq!(legacy[0], hci::COMMAND_DISALLOWED);
    assert_eq!(rig.r.commands.len(), before, "none reached R");
    assert_eq!(rig.a.count(NO_GUEST_BUFFERS), 3);
    let scannable = rig.send(Stack::Guest, 0x2036, &set_params(0, 0x0012, 0));
    assert_eq!(scannable[0], hci::SUCCESS);
    rig.r.air.peers.push(Peer::connectable(0, KEYBOARD));
    let toward_keyboard = ext_create(0, 0, 0, KEYBOARD);
    assert_eq!(rig.host(0x2043, &toward_keyboard), vec![0]);
    rig.tick();
    let host = rig.le_events(Stack::Host);
    assert_eq!((host[0][0], host[0][1]), (0x29, 0), "{host:02x?}");
}
