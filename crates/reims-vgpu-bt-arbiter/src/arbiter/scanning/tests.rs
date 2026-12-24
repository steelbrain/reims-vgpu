use super::super::le::SCAN_TIMEOUT;
use crate::arbiter::{Config, End, PREEMPTED, Stack};
use crate::hci;
use crate::rig::{Rig, count, entry, ext_create, ext_scan, legacy_scan};
use crate::virt::{Caps, Frame, Peer};
use reims_vgpu_wireless::bluetooth::sharing;

/// The guest's identity: a static random address.
const GUEST: [u8; 6] = [0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0xcf];
/// Random addresses the stacks set.
const GUEST_RANDOM: [u8; 6] = [0x21, 0x22, 0x23, 0x24, 0x25, 0xe6];
const HOST_RANDOM: [u8; 6] = [0x31, 0x32, 0x33, 0x34, 0x35, 0xc7];
/// Peers on the air.
const KEYBOARD: [u8; 6] = [0xa1, 0xa2, 0xa3, 0xa4, 0xa5, 0xc6];
const PHONE: [u8; 6] = [0xb1, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6];
const BEACON: [u8; 6] = [0xd1, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6];

/// The arbiter made with the guest's identity and `config`'s bounds, over R with `caps`, its
/// init ended, both stacks asking for every LE event.
fn rig_with(config: Config, caps: Caps) -> Rig {
    let config = Config {
        guest_address: Some(GUEST),
        ..config
    };
    let mut rig = Rig::with(config, caps);
    rig.settle();
    assert_eq!(rig.host(0x2001, &[0xff; 8]), vec![0]);
    assert_eq!(rig.send(Stack::Guest, 0x2001, &[0xff; 8]), vec![0]);
    rig
}

/// As [`rig_with`], with the default bounds.
fn rig(caps: Caps) -> Rig {
    rig_with(Config::default(), caps)
}

/// Takes the advertising reports `stack` received, each as its subevent and its address.
fn heard(rig: &mut Rig, stack: Stack) -> Vec<(u8, [u8; 6])> {
    rig.le_events(stack)
        .into_iter()
        .filter(|e| matches!(e[0], 0x02 | 0x0b | 0x0d))
        .map(|e| {
            let at = if e[0] == 0x0d { 5 } else { 4 };
            let mut address = [0u8; 6];
            address.copy_from_slice(&e[at..at + 6]);
            (e[0], address)
        })
        .collect()
}

/// The addresses R's active scans put on the air in their scan requests.
fn scan_requests(rig: &Rig) -> Vec<[u8; 6]> {
    rig.r
        .air
        .log
        .iter()
        .filter_map(|f| match f {
            Frame::ScanRequest { address } => Some(*address),
            _ => None,
        })
        .collect()
}

/// R1, the host's reconnection of a bonded keyboard while the guest holds a create open: the
/// kernel reconnects one with its accept list, a passive scan filtered by it, and a create
/// to the keyboard once it advertises. The guest's create toward a phone that is not there
/// yields to the host's scan after a second; the keyboard's report reaches the host, whose
/// create connects at once; the guest's create goes onto R again a second after it yielded,
/// and its stack sees nothing but its own completion.
#[test]
fn r1_the_hosts_keyboard_reconnects_while_the_guest_holds_a_create_open() {
    let mut rig = rig(Caps::default());
    let second = Config::default().preempt_ms;
    assert_eq!(rig.host(0x2011, &entry(KEYBOARD)), vec![0]);
    assert_eq!(rig.host(0x2041, &ext_scan(0, 1, false)), vec![0]);
    assert_eq!(rig.host(0x2042, &[1, 1, 0, 0, 0, 0]), vec![0]);
    assert!(rig.r.scanning());
    let toward_phone = ext_create(0, 0, 0, PHONE);
    assert_eq!(rig.send(Stack::Guest, 0x2043, &toward_phone), vec![0]);
    assert!(
        rig.r.creating() && !rig.r.scanning(),
        "R's scan off for the guest's create"
    );
    assert_eq!(rig.a.deadline(), Some(second));
    rig.r.air.peers.push(Peer::connectable(0, KEYBOARD));
    rig.wait(second - 1);
    rig.tick();
    assert!(rig.le_events(Stack::Host).is_empty(), "R does not scan yet");
    rig.wait(1);
    assert_eq!(rig.a.count(PREEMPTED), 1);
    assert!(
        rig.r.scanning() && !rig.r.creating(),
        "the host's scan's turn"
    );
    assert_eq!(rig.a.deadline(), Some(2 * second));
    rig.tick();
    assert_eq!(heard(&mut rig, Stack::Host), vec![(0x0d, KEYBOARD)]);
    // The kernel's reconnection: its scan off, then its create to the keyboard.
    assert_eq!(rig.host(0x2042, &[0, 0, 0, 0, 0, 0]), vec![0]);
    assert_eq!(rig.host(0x2043, &ext_create(0, 0, 0, KEYBOARD)), vec![0]);
    rig.tick();
    let host = rig.le_events(Stack::Host);
    assert_eq!(host.len(), 1, "{host:02x?}");
    assert_eq!((host[0][0], host[0][1]), (0x29, 0));
    assert_eq!(rig.now, second, "the keyboard back within the host's turn");
    let handle = hci::handle_at(&host[0], 2);
    assert_eq!(rig.a.owners.owner(handle), Stack::Host);
    assert!(
        rig.le_events(Stack::Guest).is_empty(),
        "the guest's create still open"
    );
    // The guest's create is R's again at its turn, and connects once its peer comes.
    assert_eq!(rig.a.deadline(), Some(2 * second));
    rig.wait(second - 1);
    assert!(!rig.r.creating());
    rig.wait(1);
    assert!(rig.r.creating());
    rig.r.air.peers.push(Peer::connectable(0, PHONE));
    rig.tick();
    let guest = rig.le_events(Stack::Guest);
    assert_eq!(guest.len(), 1, "{guest:02x?}");
    assert_eq!((guest[0][0], guest[0][1]), (0x29, 0));
    assert_eq!(
        rig.a.owners.owner(hci::handle_at(&guest[0], 2)),
        Stack::Guest
    );
    let connects: Vec<_> = rig
        .r
        .air
        .log
        .iter()
        .filter(|f| matches!(f, Frame::Connect { .. }))
        .cloned()
        .collect();
    let public = rig.r.caps().public;
    let want = vec![
        Frame::Connect {
            initiator: public,
            peer: KEYBOARD,
        },
        Frame::Connect {
            initiator: public,
            peer: PHONE,
        },
    ];
    assert_eq!(connects, want);
    assert!(rig.r.violations.is_empty(), "{:?}", rig.r.violations);
}

/// R11: each stack gets R's reports in its own form. The host, scanning passively with the
/// extended commands, gets the extended form and no scan responses; the guest, scanning
/// actively with the legacy ones, gets the legacy form with the scan responses, and none of
/// the extended advertising a legacy scan never reports. R scans in its one family.
#[test]
fn r11_each_stack_gets_reports_in_its_own_form() {
    let mut rig = rig(Caps::default());
    let mut phone = Peer::connectable(0, PHONE);
    phone.response = Some(vec![0x03, 0x09, 0x50, 0x68]);
    let mut beacon = Peer::beacon(1, BEACON, &[0x02, 0x01, 0x04]);
    beacon.extended_pdu = true;
    rig.r.air.peers.extend([phone, beacon]);
    assert_eq!(rig.host(0x2041, &ext_scan(0, 0, false)), vec![0]);
    assert_eq!(rig.host(0x2042, &[1, 0, 0, 0, 0, 0]), vec![0]);
    let guest_scan = legacy_scan(0, 0, true);
    assert_eq!(rig.send(Stack::Guest, 0x200b, &guest_scan), vec![0]);
    assert_eq!(rig.send(Stack::Guest, 0x200c, &[1, 0]), vec![0]);
    rig.tick();
    let host = rig.le_events(Stack::Host);
    let types: Vec<_> = host.iter().map(|e| (e[0], e[2], e[3], e[4])).collect();
    assert_eq!(
        types,
        vec![(0x0d, 0x13, 0, 0), (0x0d, 0x00, 0, 1)],
        "{host:02x?}"
    );
    assert_eq!(&host[1][5..11], &BEACON);
    let guest = rig.le_events(Stack::Guest);
    let mut adv = vec![0x02, 1, 0x00, 0x00];
    adv.extend_from_slice(&PHONE);
    adv.extend_from_slice(&[3, 0x02, 0x01, 0x06, 0xc4]);
    let mut response = vec![0x02, 1, 0x04, 0x00];
    response.extend_from_slice(&PHONE);
    response.extend_from_slice(&[4, 0x03, 0x09, 0x50, 0x68, 0xc4]);
    assert_eq!(guest, vec![adv, response]);
    let commands = &rig.r.commands;
    assert_eq!(count(commands, 0x200b) + count(commands, 0x200c), 0);
    assert!(rig.r.violations.is_empty(), "{:?}", rig.r.violations);
}

/// R11: duplicates are filtered per stack. R filters them only while every stack scanning
/// asked it to; else each stack that asked drops its own, until what it hears changes. A stack
/// starting to scan while R filters has R's scan started afresh, so that R's filter forgets
/// what the other stack was told.
#[test]
fn r11_each_stack_filters_its_own_duplicates() {
    let mut rig = rig(Caps::default());
    rig.r.air.peers.push(Peer::connectable(0, PHONE));
    assert_eq!(rig.host(0x2041, &ext_scan(0, 0, false)), vec![0]);
    assert_eq!(rig.host(0x2042, &[1, 1, 0, 0, 0, 0]), vec![0]);
    let guest_scan = legacy_scan(0, 0, false);
    assert_eq!(rig.send(Stack::Guest, 0x200b, &guest_scan), vec![0]);
    assert_eq!(rig.send(Stack::Guest, 0x200c, &[1, 0]), vec![0]);
    rig.tick();
    rig.tick();
    assert_eq!(heard(&mut rig, Stack::Host).len(), 1);
    assert_eq!(heard(&mut rig, Stack::Guest).len(), 2);
    rig.r.air.peers[0].data = vec![0x02, 0x01, 0x05];
    rig.tick();
    assert_eq!(heard(&mut rig, Stack::Host).len(), 1, "its data changed");
    assert_eq!(heard(&mut rig, Stack::Guest).len(), 1);
    // The guest stops: R filters for the host alone, and the host has heard the phone.
    assert_eq!(rig.send(Stack::Guest, 0x200c, &[0, 0]), vec![0]);
    rig.tick();
    assert!(heard(&mut rig, Stack::Host).is_empty());
    // The guest starts again, filtering too.
    assert_eq!(rig.send(Stack::Guest, 0x200c, &[1, 1]), vec![0]);
    rig.tick();
    rig.tick();
    assert!(heard(&mut rig, Stack::Host).is_empty());
    assert_eq!(heard(&mut rig, Stack::Guest), vec![(0x02, PHONE)]);
    assert!(rig.r.violations.is_empty(), "{:?}", rig.r.violations);
}

/// Where the stacks' filter policies differ, R scans unfiltered and each stack takes only what
/// its own policy takes, by its own accept list entries; where both filter, R filters by its
/// list, which holds both stacks' entries. A stack's parameters while it scans are refused, as
/// a controller refuses them.
#[test]
fn each_stack_takes_only_its_own_accept_lists_advertisers() {
    let mut rig = rig(Caps::default());
    rig.r.air.peers.extend([
        Peer::connectable(0, KEYBOARD),
        Peer::connectable(0, PHONE),
        Peer::beacon(0, BEACON, &[0x02, 0x01, 0x04]),
    ]);
    assert_eq!(rig.host(0x2011, &entry(KEYBOARD)), vec![0]);
    assert_eq!(rig.send(Stack::Guest, 0x2011, &entry(PHONE)), vec![0]);
    assert_eq!(rig.host(0x2041, &ext_scan(0, 1, false)), vec![0]);
    assert_eq!(rig.host(0x2042, &[1, 0, 0, 0, 0, 0]), vec![0]);
    let filtered = legacy_scan(0, 1, false);
    assert_eq!(rig.send(Stack::Guest, 0x200b, &filtered), vec![0]);
    assert_eq!(rig.send(Stack::Guest, 0x200c, &[1, 0]), vec![0]);
    rig.tick();
    assert_eq!(heard(&mut rig, Stack::Host), vec![(0x0d, KEYBOARD)]);
    assert_eq!(heard(&mut rig, Stack::Guest), vec![(0x02, PHONE)]);
    let unfiltered = legacy_scan(0, 0, false);
    let refused = rig.send(Stack::Guest, 0x200b, &unfiltered);
    assert_eq!(refused, vec![hci::COMMAND_DISALLOWED], "while it scans");
    assert_eq!(rig.send(Stack::Guest, 0x200c, &[0, 0]), vec![0]);
    assert_eq!(rig.send(Stack::Guest, 0x200b, &unfiltered), vec![0]);
    assert_eq!(rig.send(Stack::Guest, 0x200c, &[1, 0]), vec![0]);
    rig.tick();
    assert_eq!(heard(&mut rig, Stack::Host), vec![(0x0d, KEYBOARD)]);
    let guest = heard(&mut rig, Stack::Guest);
    let want = vec![(0x02, KEYBOARD), (0x02, PHONE), (0x02, BEACON)];
    assert_eq!(guest, want);
    assert!(rig.r.violations.is_empty(), "{:?}", rig.r.violations);
}

/// R6, a divergence kept: R scans under one own address type, the host's, so the guest's
/// active scan's requests carry the host's address (here R's public one, the host's
/// identity), never the random address the guest asked to scan under.
#[test]
fn r6_the_guests_scan_requests_carry_the_hosts_address() {
    let mut rig = rig(Caps::default());
    rig.r.air.peers.push(Peer::connectable(0, PHONE));
    assert_eq!(rig.host(0x2005, &HOST_RANDOM), vec![0]);
    assert_eq!(rig.host(0x2041, &ext_scan(0, 0, false)), vec![0]);
    assert_eq!(rig.send(Stack::Guest, 0x2005, &GUEST_RANDOM), vec![0]);
    let active = ext_scan(1, 0, true);
    assert_eq!(rig.send(Stack::Guest, 0x2041, &active), vec![0]);
    let on = [1, 0, 0, 0, 0, 0];
    assert_eq!(rig.send(Stack::Guest, 0x2042, &on), vec![0]);
    rig.tick();
    assert_eq!(heard(&mut rig, Stack::Guest), vec![(0x0d, PHONE)]);
    assert_eq!(scan_requests(&rig), vec![rig.r.caps().public]);
}

/// A stack's duration and period are its own, kept here, R scanning without them: the guest's
/// duration ends its part of R's scan with no LE Scan Timeout, as it has a period, which starts
/// it again with its duplicate filter afresh; the host's ends its part with LE Scan Timeout. R
/// never scans for a stack whose part is over. An LE Scan Timeout from R, whose scans have no
/// duration, goes to neither stack.
#[test]
fn durations_and_periods_are_each_stacks_own() {
    let mut rig = rig(Caps::default());
    rig.r.air.peers.push(Peer::connectable(0, PHONE));
    assert_eq!(rig.host(0x2041, &ext_scan(0, 0, false)), vec![0]);
    // 1 s, no period.
    assert_eq!(rig.host(0x2042, &[1, 1, 100, 0, 0, 0]), vec![0]);
    assert_eq!(rig.a.deadline(), Some(1000));
    let passive = ext_scan(0, 0, false);
    assert_eq!(rig.send(Stack::Guest, 0x2041, &passive), vec![0]);
    // 500 ms in each 1.28 s, its duplicate filter afresh in each.
    let timed = [1, 2, 50, 0, 1, 0];
    assert_eq!(rig.send(Stack::Guest, 0x2042, &timed), vec![0]);
    assert_eq!(rig.a.deadline(), Some(500));
    rig.tick();
    assert_eq!(heard(&mut rig, Stack::Host).len(), 1);
    assert_eq!(heard(&mut rig, Stack::Guest).len(), 1);
    rig.wait(500);
    assert!(rig.r.scanning(), "for the host");
    rig.tick();
    assert!(heard(&mut rig, Stack::Host).is_empty(), "a duplicate");
    assert!(
        rig.le_events(Stack::Guest).is_empty(),
        "no timeout: it has a period"
    );
    rig.wait(500);
    assert_eq!(rig.le_events(Stack::Host), vec![vec![0x11]]);
    assert!(!rig.r.scanning());
    assert_eq!(rig.a.deadline(), Some(1280));
    rig.wait(280);
    assert!(rig.r.scanning());
    rig.tick();
    assert_eq!(heard(&mut rig, Stack::Guest), vec![(0x0d, PHONE)], "afresh");
    assert!(
        rig.le_events(Stack::Host).is_empty(),
        "the host's scan is over"
    );
    assert_eq!(rig.a.deadline(), Some(1780));
    let timeout = hci::Event {
        code: hci::LE_META,
        params: vec![0x11],
    };
    rig.a.input(End::Real, &timeout.h4());
    rig.settle();
    assert_eq!(rig.a.count(SCAN_TIMEOUT), 1);
    assert!(rig.le_events(Stack::Host).is_empty() && rig.le_events(Stack::Guest).is_empty());
    assert!(rig.r.violations.is_empty(), "{:?}", rig.r.violations);
}

/// A create on the filter accept list is a passive scan over the stack's own entries: the
/// host's keyboard, on R's list too, advertising does not connect the guest; the guest's phone
/// advertising makes the guest's create one to the phone, which connects. R never takes a
/// create on its merged list. A create's scan timing is refused as R refuses it.
#[test]
fn an_accept_list_create_waits_for_one_of_the_stacks_own_entries() {
    let mut rig = rig(Caps::default());
    assert_eq!(rig.host(0x2011, &entry(KEYBOARD)), vec![0]);
    assert_eq!(rig.send(Stack::Guest, 0x2011, &entry(PHONE)), vec![0]);
    rig.r.air.peers.push(Peer::connectable(0, KEYBOARD));
    let mut long_window = ext_create(1, 0, 0, [0; 6]);
    long_window[12] = 0x70;
    let refused = rig.send(Stack::Guest, 0x2043, &long_window);
    assert_eq!(refused, vec![hci::INVALID_PARAMETERS]);
    let on_its_list = ext_create(1, 0, 0, [0; 6]);
    assert_eq!(rig.send(Stack::Guest, 0x2043, &on_its_list), vec![0]);
    assert!(rig.r.scanning() && !rig.r.creating());
    rig.tick();
    assert!(!rig.r.creating(), "the host's keyboard is not the guest's");
    assert!(rig.le_events(Stack::Host).is_empty() && rig.le_events(Stack::Guest).is_empty());
    rig.r.air.peers.push(Peer::connectable(0, PHONE));
    rig.tick();
    assert!(rig.r.creating() && !rig.r.scanning());
    rig.tick();
    let guest = rig.le_events(Stack::Guest);
    assert_eq!(guest.len(), 1, "{guest:02x?}");
    assert_eq!((guest[0][0], guest[0][1]), (0x29, 0));
    assert_eq!(&guest[0][6..12], &PHONE);
    assert_eq!(count(&rig.r.commands, 0x2043), 1);
    let to_keyboard = |f: &Frame| matches!(f, Frame::Connect { peer, .. } if *peer == KEYBOARD);
    assert!(!rig.r.air.log.iter().any(to_keyboard));
    assert!(!rig.r.scanning());
    assert!(rig.r.violations.is_empty(), "{:?}", rig.r.violations);
}

/// A stack's cancel of its create on the filter accept list ends it here: a Command Complete,
/// then a failed completion, and R's scan for it stops.
#[test]
fn an_accept_list_create_cancelled_ends_here_with_its_scan() {
    let mut rig = rig(Caps::default());
    assert_eq!(rig.host(0x2011, &entry(KEYBOARD)), vec![0]);
    assert_eq!(rig.host(0x2043, &ext_create(1, 0, 0, [0; 6])), vec![0]);
    assert!(rig.r.scanning());
    let refused = rig.host(0x2011, &entry(PHONE));
    assert_eq!(refused, vec![hci::COMMAND_DISALLOWED], "its list in use");
    assert_eq!(rig.host(0x200e, &[]), vec![0]);
    let host = rig.le_events(Stack::Host);
    assert_eq!(host.len(), 1);
    assert_eq!((host[0][0], host[0][1]), (0x29, hci::UNKNOWN_CONNECTION));
    assert!(!rig.r.scanning());
    assert_eq!(count(&rig.r.commands, 0x200e), 0);
    assert_eq!(rig.host(0x200e, &[]), vec![hci::COMMAND_DISALLOWED]);
}

/// R's LE Coded scanning is learned at the init: R that has LE Coded but refuses to scan on it
/// is taken as without it, the stacks told so and a scan on it refused as such a controller
/// refuses it; R that scans on it scans on it for a stack.
#[test]
fn le_coded_scans_go_only_where_r_takes_them() {
    let coded = [0, 0, 0x04, 0, 0x60, 0, 0x30, 0];
    let mut rig = rig(Caps {
        coded: true,
        ..Caps::default()
    });
    assert_eq!(rig.host(0x2003, &[])[2] & 0x08, 0, "no LE Coded told");
    assert_eq!(count(&rig.r.commands, 0x2041), 2, "the init's probes");
    assert_eq!(rig.send(Stack::Guest, 0x2041, &coded), vec![0x11]);
    let one_m = ext_scan(0, 0, false);
    assert_eq!(rig.send(Stack::Guest, 0x2041, &one_m), vec![0]);
    let mut rig = rig_with(
        Config::default(),
        Caps {
            coded: true,
            coded_scan: true,
            ..Caps::default()
        },
    );
    assert_eq!(rig.host(0x2003, &[])[2] & 0x08, 0x08);
    assert_eq!(rig.send(Stack::Guest, 0x2041, &coded), vec![0]);
    let on = [1, 0, 0, 0, 0, 0];
    assert_eq!(rig.send(Stack::Guest, 0x2042, &on), vec![0]);
    assert!(rig.r.scanning());
    assert!(rig.r.violations.is_empty(), "{:?}", rig.r.violations);
}

/// Where R fails LE Set Extended Scan Parameters as unknown, as some chips do that claim it, R
/// scans with the legacy commands beside its extended advertising, and each stack still gets
/// its reports in its own form.
#[test]
fn r_scans_with_the_legacy_commands_where_its_extended_ones_fail() {
    let mut rig = rig(Caps {
        unimplemented: &[0x2041, 0x2042],
        legacy_in_extended: true,
        ..Caps::default()
    });
    rig.r.air.peers.push(Peer::connectable(0, PHONE));
    assert_eq!(rig.host(0x2041, &ext_scan(0, 0, false)), vec![0]);
    assert_eq!(rig.host(0x2042, &[1, 0, 0, 0, 0, 0]), vec![0]);
    let guest_scan = legacy_scan(0, 0, false);
    assert_eq!(rig.send(Stack::Guest, 0x200b, &guest_scan), vec![0]);
    assert_eq!(rig.send(Stack::Guest, 0x200c, &[1, 0]), vec![0]);
    assert!(rig.r.scanning());
    let commands = &rig.r.commands;
    assert_eq!(count(commands, 0x2041), 1, "the init's probe");
    assert_eq!(count(commands, 0x2042), 0);
    assert_eq!(count(commands, 0x200b), 1);
    rig.tick();
    assert_eq!(heard(&mut rig, Stack::Host), vec![(0x0d, PHONE)]);
    assert_eq!(heard(&mut rig, Stack::Guest), vec![(0x02, PHONE)]);
    assert!(rig.r.violations.is_empty(), "{:?}", rig.r.violations);
}

/// A macOS guest that uses advertising sets scans with the extended commands and leaves its LE
/// event mask at the subevents 1 to 5. It gets the extended reports all the same, as macOS relies
/// on; the host, whose mask leaves them out, gets none. A guest that scans with the legacy
/// commands gets the legacy form alone.
#[test]
fn a_guest_hears_in_the_form_it_scans_in_whatever_its_mask() {
    for extended in [true, false] {
        let mut rig = rig(Caps::default());
        let mask = [0x1f, 0, 0, 0, 0, 0, 0, 0];
        rig.a.attach_guest();
        rig.put(Stack::Guest, &sharing::hello(GUEST, extended));
        assert_eq!(rig.host(0x2001, &mask), vec![0]);
        assert_eq!(rig.send(Stack::Guest, 0x2001, &mask), vec![0]);
        assert_eq!(rig.host(0x2041, &ext_scan(0, 0, false)), vec![0]);
        assert_eq!(rig.host(0x2042, &[1, 1, 0, 0, 0, 0]), vec![0]);
        let (params, scan, enable, on): (u16, _, u16, &[u8]) = if extended {
            (0x2041, ext_scan(1, 0, false), 0x2042, &[1, 1, 0, 0, 0, 0])
        } else {
            (0x200b, legacy_scan(1, 0, false), 0x200c, &[1, 1])
        };
        assert_eq!(rig.send(Stack::Guest, 0x2005, &GUEST_RANDOM), vec![0]);
        assert_eq!(rig.send(Stack::Guest, params, &scan), vec![0]);
        assert_eq!(rig.send(Stack::Guest, enable, on), vec![0]);
        rig.r.air.peers.push(Peer::connectable(0, PHONE));
        rig.tick();
        let form = if extended { 0x0d } else { 0x02 };
        assert_eq!(heard(&mut rig, Stack::Guest), vec![(form, PHONE)]);
        assert!(heard(&mut rig, Stack::Host).is_empty());
        assert!(rig.r.violations.is_empty(), "{:?}", rig.r.violations);
    }
}

/// Each stack's duplicate filter is bounded by [`Config::seen`]: past it, the advertiser heard
/// longest ago is forgotten, and reported again.
#[test]
fn a_stacks_duplicate_filter_past_its_room_reports_again() {
    let config = Config {
        seen: 2,
        ..Config::default()
    };
    let mut rig = rig_with(config, Caps::default());
    for address in [KEYBOARD, PHONE] {
        rig.r.air.peers.push(Peer::connectable(0, address));
    }
    assert_eq!(rig.host(0x2041, &ext_scan(0, 0, false)), vec![0]);
    assert_eq!(rig.host(0x2042, &[1, 1, 0, 0, 0, 0]), vec![0]);
    let guest_scan = legacy_scan(0, 0, false);
    assert_eq!(rig.send(Stack::Guest, 0x200b, &guest_scan), vec![0]);
    assert_eq!(rig.send(Stack::Guest, 0x200c, &[1, 0]), vec![0]);
    rig.tick();
    rig.tick();
    assert_eq!(heard(&mut rig, Stack::Host).len(), 2, "within its room");
    rig.r
        .air
        .peers
        .push(Peer::beacon(0, BEACON, &[0x02, 0x01, 0x04]));
    rig.tick();
    let beacon = heard(&mut rig, Stack::Host);
    assert_eq!(
        beacon,
        vec![(0x0d, BEACON)],
        "the keyboard forgotten for it"
    );
    rig.tick();
    assert_eq!(
        heard(&mut rig, Stack::Host).len(),
        3,
        "each forgotten in turn"
    );
}
