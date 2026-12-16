use reims_vgpu_wireless::bluetooth::sharing;

use super::POWER_OFF;
use crate::arbiter::bredr_state::ASLEEP;
use crate::arbiter::{Arbiter, Config, End, GUEST_GONE, HELD_LINK_ENDED, NO_IDENTITY, Stack};
use crate::conn::DEFAULT_MASK;
use crate::hci::{self, Command};
use crate::rig::Rig;
use crate::virt::{Caps, Peer};

/// The guest's identity: a static random address.
const GUEST: [u8; 6] = [0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0xcf];
/// Peers on the air, over LE.
const KEYBOARD: [u8; 6] = [0xa1, 0xa2, 0xa3, 0xa4, 0xa5, 0xc6];
const PHONE: [u8; 6] = [0xb1, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6];
const WATCH: [u8; 6] = [0xc1, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6];
const BEACON: [u8; 6] = [0xd1, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6];
/// Peers over BR/EDR.
const HEADSET: [u8; 6] = [0x11, 0x12, 0x13, 0x14, 0x15, 0x16];
const SPEAKER: [u8; 6] = [0x21, 0x22, 0x23, 0x24, 0x25, 0x26];

/// The arbiter with the guest's identity over R with the default capabilities, its init ended,
/// both stacks asking for every LE event.
fn rig() -> Rig {
    let config = Config {
        guest_address: Some(GUEST),
        ..Config::default()
    };
    let mut rig = Rig::with(config, Caps::default());
    rig.settle();
    assert_eq!(rig.host(0x2001, &[0xff; 8]), vec![0]);
    assert_eq!(rig.send(Stack::Guest, 0x2001, &[0xff; 8]), vec![0]);
    rig
}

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

/// LE Set Extended Scan Parameters' for a passive scan on LE 1M, filter policy 0.
fn ext_scan() -> Vec<u8> {
    vec![0, 0, 0x01, 0, 0x60, 0, 0x30, 0]
}

/// LE Set Extended Advertising Parameters' for connectable set 0, no filter.
fn set_params() -> Vec<u8> {
    let mut p = vec![0, 0x13, 0x00];
    p.extend_from_slice(&[0xa0, 0, 0, 0xa0, 0, 0, 0x07, 0, 0]);
    p.extend_from_slice(&[0; 6]);
    p.extend_from_slice(&[0, 0x7f, 1, 0, 1, 0, 0]);
    p
}

/// An accept list command's parameters for public address `address`.
fn entry(address: [u8; 6]) -> Vec<u8> {
    let mut p = vec![0x00];
    p.extend_from_slice(&address);
    p
}

/// [`rig`] where each stack has a link of its own, made by its create (the host's to its
/// keyboard, the guest's to its phone), with their handles.
fn linked() -> (Rig, u16, u16) {
    let mut rig = rig();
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

/// `stack` scans passively and advertises on a set of its own.
fn scan_and_advertise(rig: &mut Rig, stack: Stack) {
    assert_eq!(rig.send(stack, 0x2041, &ext_scan()), vec![0]);
    assert_eq!(rig.send(stack, 0x2042, &[1, 0, 0, 0, 0, 0]), vec![0]);
    assert_eq!(rig.send(stack, 0x2036, &set_params())[0], 0);
    assert_eq!(rig.send(stack, 0x2039, &[1, 1, 0, 0, 0, 0]), vec![0]);
}

/// R7: the guest's Reset resets its own view alone, and R never sees it. The guest's link ends,
/// its scan stops, its set goes from R, the entry it alone held leaves R's accept list, its
/// address resolution goes off and its LE event mask is the default again; the guest hears
/// only its Reset's answer, and nothing of its link after. The host's link, scan, set and
/// entry stay as they were, and the host goes on hearing its reports.
#[test]
fn r7_a_guest_reset_leaves_the_hosts_link_and_scan() {
    let (mut rig, host, guest) = linked();
    assert_eq!(rig.send(Stack::Guest, 0x202d, &[1]), vec![0]);
    for stack in [Stack::Host, Stack::Guest] {
        assert_eq!(rig.send(stack, 0x2011, &entry(WATCH)), vec![0]);
        scan_and_advertise(&mut rig, stack);
    }
    assert_eq!(rig.send(Stack::Guest, 0x2011, &entry(PHONE)), vec![0]);
    let before = rig.r.commands.len();
    rig.take_all(Stack::Host);
    rig.take_all(Stack::Guest);
    assert_eq!(rig.send(Stack::Guest, hci::RESET, &[]), vec![0]);
    let heard = rig.take_all(Stack::Guest);
    assert!(heard.is_empty(), "its Reset's answer alone: {heard:02x?}");
    let sent = rig.r.commands[before..].to_vec();
    assert!(!sent.contains(&hci::RESET), "{sent:04x?}");
    assert!(!rig.r.links.contains_key(&guest));
    assert!(rig.r.links.contains_key(&host));
    assert!(rig.a.sets.of(Stack::Guest).is_empty());
    assert!(rig.a.sets.any_enabled(Stack::Host));
    assert_eq!(rig.a.accept.held_by(Stack::Guest), 0);
    assert_eq!(rig.a.accept.held_by(Stack::Host), 1);
    let removes = sent.iter().filter(|&&op| op == 0x2012).count();
    assert_eq!(removes, 1, "the phone's entry alone: {sent:04x?}");
    assert!(!*rig.a.resolution.get(Stack::Guest));
    assert_eq!(*rig.a.masks.get(Stack::Guest), DEFAULT_MASK);
    assert!(rig.r.scanning());
    let beacon = Peer::beacon(0, BEACON, &[0x02, 0x01, 0x04]);
    rig.r.air.peers.push(beacon);
    rig.tick();
    // The host's scan goes on; nothing of the guest's link reaches it.
    let codes: Vec<u8> = rig.events(Stack::Host).iter().map(|e| e.code).collect();
    assert!(codes.contains(&hci::LE_META), "{codes:02x?}");
    assert!(!codes.contains(&hci::DISCONNECTION_COMPLETE));
    let heard = rig.take_all(Stack::Guest);
    assert!(heard.is_empty(), "nothing of its link: {heard:02x?}");
    assert_eq!(rig.a.owners.given(guest), None, "its link's end freed it");
    assert!(!rig.a.buffers.forgotten(guest));
    assert!(rig.r.violations.is_empty(), "{:?}", rig.r.violations);
}

/// The host's Reset resets the host's view alone, as the guest's does, and R never sees it:
/// the host's link ends, its scan and set go, page and inquiry scan go off, the event filter is
/// cleared and an inquiry ends; the guest's link, scan and set stay, and the guest goes on
/// hearing its reports. The host hears its Reset's answer and the liveness probe alone.
#[test]
fn a_host_reset_leaves_the_guests_link_and_scan() {
    let (mut rig, host, guest) = linked();
    for stack in [Stack::Host, Stack::Guest] {
        scan_and_advertise(&mut rig, stack);
    }
    let before = rig.r.commands.len();
    rig.take_all(Stack::Host);
    rig.take_all(Stack::Guest);
    assert_eq!(rig.host(hci::RESET, &[]), vec![0]);
    let heard = rig.take_all(Stack::Host);
    let probe = event(hci::LINK_KEY_REQUEST, &[0; 6]);
    assert_eq!(heard, vec![probe], "the liveness probe alone");
    let sent = rig.r.commands[before..].to_vec();
    assert!(!sent.contains(&hci::RESET), "{sent:04x?}");
    for op in [0x0406, 0x0c1a, 0x0c05, 0x0402, 0x0404] {
        assert!(sent.contains(&op), "{op:#06x}: {sent:04x?}");
    }
    assert!(!rig.r.links.contains_key(&host));
    assert!(rig.r.links.contains_key(&guest));
    assert!(rig.a.sets.of(Stack::Host).is_empty());
    assert!(rig.a.sets.any_enabled(Stack::Guest));
    let beacon = Peer::beacon(0, BEACON, &[0x02, 0x01, 0x04]);
    rig.r.air.peers.push(beacon);
    rig.tick();
    let reports = rig.le_events(Stack::Guest);
    assert!(!reports.is_empty(), "the guest's scan goes on");
    let heard = rig.take_all(Stack::Host);
    assert!(heard.is_empty(), "nothing of its link: {heard:02x?}");
    assert!(rig.r.violations.is_empty(), "{:?}", rig.r.violations);
}

/// The guest's create on R is cancelled at its Reset, and its completion goes to neither stack;
/// R is free for the host's create after.
#[test]
fn a_guest_reset_cancels_its_create_on_r() {
    let mut rig = rig();
    let toward_phone = ext_create(0, 0, 0, PHONE);
    assert_eq!(rig.send(Stack::Guest, 0x2043, &toward_phone), vec![0]);
    assert!(rig.r.creating());
    rig.take_all(Stack::Guest);
    assert_eq!(rig.send(Stack::Guest, hci::RESET, &[]), vec![0]);
    rig.tick();
    assert!(!rig.r.creating());
    let heard = rig.take_all(Stack::Guest);
    assert!(heard.is_empty(), "{heard:02x?}");
    assert!(rig.take_all(Stack::Host).is_empty());
    rig.r.air.peers.push(Peer::connectable(0, KEYBOARD));
    let toward_keyboard = ext_create(0, 0, 0, KEYBOARD);
    assert_eq!(rig.host(0x2043, &toward_keyboard), vec![0]);
    rig.tick();
    let host = rig.le_events(Stack::Host);
    assert_eq!((host[0][0], host[0][1]), (0x29, 0), "{host:02x?}");
    assert!(rig.r.violations.is_empty(), "{:?}", rig.r.violations);
}

/// An arbiter whose init of R ended, R scripted by the test.
fn raw() -> Arbiter {
    raw_with(Caps::default())
}

/// [`raw`] over R with `caps`.
fn raw_with(caps: Caps) -> Arbiter {
    let mut rig = Rig::new(caps);
    rig.settle();
    assert!(rig.a.ready());
    rig.a
}

/// The H4 bytes of a command.
fn command(opcode: u16, params: &[u8]) -> Vec<u8> {
    hci::Command {
        opcode,
        params: params.to_vec(),
    }
    .h4()
}

/// The H4 bytes of an event.
fn event(code: u8, params: &[u8]) -> Vec<u8> {
    hci::Event {
        code,
        params: params.to_vec(),
    }
    .h4()
}

/// The H4 bytes of an ACL packet on `handle` carrying `data`.
fn acl(handle: u16, data: &[u8]) -> Vec<u8> {
    let mut out = vec![hci::ACL];
    out.extend_from_slice(&(handle | 0x2000).to_le_bytes());
    out.extend_from_slice(&u16::try_from(data.len()).unwrap().to_le_bytes());
    out.extend_from_slice(data);
    out
}

/// Every packet waiting for `end`.
fn drain(a: &mut Arbiter, end: End) -> Vec<Vec<u8>> {
    std::iter::from_fn(|| a.next_packet(end)).collect()
}

/// The opcode of an H4 command packet.
fn opcode(packet: &[u8]) -> u16 {
    assert_eq!(packet[0], hci::COMMAND, "a command: {packet:02x?}");
    u16::from_le_bytes([packet[1], packet[2]])
}

/// The opcodes of the commands in `sent`, in order.
fn opcodes(sent: &[Vec<u8>]) -> Vec<u16> {
    let mut out = Vec::new();
    for p in sent {
        out.push(opcode(p));
    }
    out
}

/// R, scripted: answers each command waiting for it with success, by Command Status where a
/// controller answers it so, and gives back the commands in order.
fn answer_r(a: &mut Arbiter) -> Vec<Vec<u8>> {
    let mut sent = Vec::new();
    while let Some(p) = a.next_packet(End::Real) {
        let op = opcode(&p);
        let [lo, hi] = op.to_le_bytes();
        let answer = if hci::answered_by_status(op) {
            event(hci::COMMAND_STATUS, &[0, 1, lo, hi])
        } else {
            event(hci::COMMAND_COMPLETE, &[1, lo, hi, 0])
        };
        a.input(End::Real, &answer);
        sent.push(p);
    }
    sent
}

/// Create Connection's parameters toward `peer`.
fn create_connection(peer: [u8; 6]) -> Vec<u8> {
    let mut p = peer.to_vec();
    p.extend_from_slice(&[0x18, 0xcc, 0x01, 0x00, 0x00, 0x00, 0x01]);
    p
}

/// The H4 bytes of R's Connection Complete with `status` for an ACL link to `peer` on
/// `handle`.
fn connection_complete(status: u8, handle: u16, peer: [u8; 6]) -> Vec<u8> {
    let mut p = vec![status];
    p.extend_from_slice(&handle.to_le_bytes());
    p.extend_from_slice(&peer);
    p.extend_from_slice(&[0x01, 0x00]);
    event(hci::CONNECTION_COMPLETE, &p)
}

/// The H4 bytes of the arbiter's answer to a stack's Reset.
fn reset_done() -> Vec<u8> {
    event(hci::COMMAND_COMPLETE, &[1, 0x03, 0x0c, 0])
}

/// The host's Reset ends its classic link with reason 0x15 and cancels the classic Create
/// Connection R took, before its BR/EDR state goes back; the host hears only its Reset's
/// answer and the liveness probe. The cancelled create's completion (Unknown Connection
/// Identifier, as R ends a cancelled one) and the link's Disconnection Complete go to neither
/// stack.
#[test]
fn the_hosts_reset_ends_its_link_and_cancels_its_classic_create() {
    let mut a = raw();
    a.input(End::Real, &connection_complete(0x00, 0x0040, SPEAKER));
    a.input(End::Host, &command(0x0405, &create_connection(HEADSET)));
    answer_r(&mut a);
    drain(&mut a, End::Host);
    a.input(End::Host, &command(hci::RESET, &[]));
    let sent = answer_r(&mut a);
    let ops = opcodes(&sent);
    assert_eq!(ops, vec![0x0406, 0x0408, 0x0c1a, 0x0c05, 0x0402, 0x0404]);
    assert_eq!(sent[0], command(0x0406, &[0x40, 0x00, POWER_OFF]));
    assert_eq!(sent[1], command(0x0408, &HEADSET));
    let probe = event(hci::LINK_KEY_REQUEST, &[0; 6]);
    assert_eq!(drain(&mut a, End::Host), vec![reset_done(), probe]);
    a.input(End::Real, &connection_complete(0x02, 0x0000, HEADSET));
    let ended = event(hci::DISCONNECTION_COMPLETE, &[0, 0x40, 0x00, 0x16]);
    a.input(End::Real, &ended);
    assert!(drain(&mut a, End::Host).is_empty());
    assert!(drain(&mut a, End::Guest).is_empty());
    assert!(a.next_packet(End::Real).is_none());
    assert_eq!(a.buffers.len(), 0, "its end freed the link");
}

/// A link the host's cancelled classic create made, in the race with the cancel, goes to
/// neither stack: it is disconnected with reason 0x15, R's events and data for it go nowhere,
/// the host's data on it never reaches R, and its Disconnection Complete frees it.
#[test]
fn a_cancelled_classic_creates_late_link_reaches_neither_stack() {
    let mut a = raw();
    a.input(End::Host, &command(0x0405, &create_connection(HEADSET)));
    answer_r(&mut a);
    a.input(End::Host, &command(hci::RESET, &[]));
    answer_r(&mut a);
    drain(&mut a, End::Host);
    a.input(End::Real, &connection_complete(0x00, 0x0041, HEADSET));
    let sent = answer_r(&mut a);
    assert_eq!(sent, vec![command(0x0406, &[0x41, 0x00, POWER_OFF])]);
    let change = event(hci::ENCRYPTION_CHANGE, &[0, 0x41, 0x00, 1]);
    a.input(End::Real, &change);
    a.input(End::Real, &acl(0x0041, &[1]));
    a.input(End::Host, &acl(0x0041, &[2]));
    assert!(a.next_packet(End::Real).is_none());
    let ended = event(hci::DISCONNECTION_COMPLETE, &[0, 0x41, 0x00, 0x16]);
    a.input(End::Real, &ended);
    assert!(drain(&mut a, End::Host).is_empty());
    assert!(drain(&mut a, End::Guest).is_empty());
    assert_eq!(a.buffers.len(), 0, "its end freed the link");
}

/// A stack has one classic create at most, as R takes one: the host's second, while its first
/// is on R, is refused with Command Disallowed and never reaches R; the host's Reset cancels
/// the first, whose completion then goes to neither stack.
#[test]
fn the_hosts_second_classic_create_is_refused_while_its_first_runs() {
    let mut a = raw();
    a.input(End::Host, &command(0x0405, &create_connection(SPEAKER)));
    answer_r(&mut a);
    drain(&mut a, End::Host);
    a.input(End::Host, &command(0x0405, &create_connection(HEADSET)));
    assert!(a.next_packet(End::Real).is_none());
    let refused = event(hci::COMMAND_STATUS, &[0x0c, 1, 0x05, 0x04]);
    assert_eq!(drain(&mut a, End::Host), vec![refused]);
    a.input(End::Host, &command(hci::RESET, &[]));
    let sent = answer_r(&mut a);
    let ops = opcodes(&sent);
    assert_eq!(ops, vec![0x0408, 0x0c1a, 0x0c05, 0x0402, 0x0404]);
    assert_eq!(sent[0], command(0x0408, &SPEAKER));
    drain(&mut a, End::Host);
    a.input(End::Real, &connection_complete(0x02, 0x0000, SPEAKER));
    assert!(drain(&mut a, End::Host).is_empty());
    assert!(drain(&mut a, End::Guest).is_empty());
}

/// The H4 bytes of R's Number Of Completed Packets: `n` of `handle`'s.
fn nocp(handle: u16, n: u16) -> Vec<u8> {
    let mut p = vec![1];
    p.extend_from_slice(&handle.to_le_bytes());
    p.extend_from_slice(&n.to_le_bytes());
    event(hci::NUMBER_OF_COMPLETED_PACKETS, &p)
}

/// The H4 bytes of R's Disconnection Complete for `handle`, ended by the local host.
fn ended(handle: u16) -> Vec<u8> {
    let [lo, hi] = handle.to_le_bytes();
    event(hci::DISCONNECTION_COMPLETE, &[0, lo, hi, 0x16])
}

/// [`raw`] where the host's classic link to the speaker had 2 packets on R when the host reset,
/// and R has made the host's new link to the headset since, on 0x0041. Of R's 10 BR/EDR
/// buffers, 8 are the host's and 2 the guest's.
fn reset_with_two_on_r() -> Arbiter {
    let mut a = raw_with(Caps {
        acl_buffers: (1021, 10),
        ..Caps::default()
    });
    a.input(End::Real, &connection_complete(0x00, 0x0040, SPEAKER));
    for n in 0..2 {
        a.input(End::Host, &acl(0x0040, &[n]));
    }
    assert_eq!(drain(&mut a, End::Real).len(), 2);
    a.input(End::Host, &command(hci::RESET, &[]));
    answer_r(&mut a);
    drain(&mut a, End::Host);
    let link = connection_complete(0x00, 0x0041, HEADSET);
    a.input(End::Real, &link);
    assert_eq!(drain(&mut a, End::Host), vec![link]);
    a
}

/// After the host's Reset, while its ended link's 2 packets are still on R, the host's new link
/// sends its full share of 8 buffers: 6 reach R at once and the other 2 as R frees the old
/// ones, every packet in order, and R never holds more than the host's 8. None is dropped.
#[test]
fn after_its_reset_the_hosts_full_share_reaches_r_in_order() {
    let mut a = reset_with_two_on_r();
    let sent: Vec<Vec<u8>> = (0..8).map(|n| acl(0x0041, &[n])).collect();
    for p in &sent {
        a.input(End::Host, p);
    }
    let mut on_r = drain(&mut a, End::Real);
    assert_eq!(on_r, sent[..6]);
    a.input(End::Real, &nocp(0x0040, 1));
    on_r.extend(drain(&mut a, End::Real));
    assert_eq!(on_r, sent[..7]);
    a.input(End::Real, &ended(0x0040));
    on_r.extend(drain(&mut a, End::Real));
    assert_eq!(on_r, sent);
    let heard = drain(&mut a, End::Host);
    assert!(heard.is_empty(), "nothing of the old link: {heard:02x?}");
    let past = "ACL data from H past its share of R's buffers, dropped";
    assert_eq!(a.count(past), 0);
}

/// A host that breaks flow control after its Reset, sending past its share, fills its hold with
/// its share of 8, and its next packet is dropped and counted; the held go to R in order as R
/// frees room.
#[test]
fn the_hosts_data_past_its_hold_is_dropped_and_counted() {
    let mut a = reset_with_two_on_r();
    let sent: Vec<Vec<u8>> = (0..15).map(|n| acl(0x0041, &[n])).collect();
    for p in &sent {
        a.input(End::Host, p);
    }
    let past = "ACL data from H past its hold after its Reset, dropped";
    assert_eq!(a.count(past), 1);
    let mut on_r = drain(&mut a, End::Real);
    assert_eq!(on_r, sent[..6]);
    a.input(End::Real, &nocp(0x0040, 2));
    a.input(End::Real, &ended(0x0040));
    a.input(End::Real, &nocp(0x0041, 6));
    on_r.extend(drain(&mut a, End::Real));
    assert_eq!(on_r, sent[..14]);
    assert_eq!(drain(&mut a, End::Host), vec![nocp(0x0041, 6)]);
}

/// The host's new link ends while 2 of its packets are held: they go with it, each dropped and
/// counted, and none reaches R as R frees the old link's room.
#[test]
fn held_data_goes_with_its_link_and_is_counted() {
    let mut a = reset_with_two_on_r();
    for n in 0..8 {
        a.input(End::Host, &acl(0x0041, &[n]));
    }
    assert_eq!(drain(&mut a, End::Real).len(), 6);
    let link_ended = ended(0x0041);
    a.input(End::Real, &link_ended);
    assert_eq!(drain(&mut a, End::Host), vec![link_ended]);
    assert_eq!(a.count(HELD_LINK_ENDED), 2);
    a.input(End::Real, &nocp(0x0040, 2));
    a.input(End::Real, &ended(0x0040));
    assert!(a.next_packet(End::Real).is_none());
}

/// Held packets never reach a link R makes again on their handle: not after their link's
/// Disconnection Complete, nor where R makes it again with none (an R breaking the
/// specification), which ends the held link as well and counts its held packets.
#[test]
fn held_data_never_reaches_a_new_link_on_its_handle() {
    for with_end in [true, false] {
        let mut a = reset_with_two_on_r();
        for n in 0..8 {
            a.input(End::Host, &acl(0x0041, &[n]));
        }
        assert_eq!(drain(&mut a, End::Real).len(), 6);
        if with_end {
            a.input(End::Real, &ended(0x0041));
        }
        a.input(End::Real, &connection_complete(0x00, 0x0041, SPEAKER));
        assert_eq!(a.count(HELD_LINK_ENDED), 2, "{with_end}");
        a.input(End::Real, &nocp(0x0040, 2));
        a.input(End::Real, &ended(0x0040));
        assert!(a.next_packet(End::Real).is_none(), "{with_end}");
        let fresh = acl(0x0041, &[9]);
        a.input(End::Host, &fresh);
        assert_eq!(drain(&mut a, End::Real), vec![fresh], "{with_end}");
    }
}

/// A guest that goes is detached: its view resets as at its Reset (its link ends, its scan
/// stops, its set and its entry go from R), no one hears it, and R never sees a Reset; the
/// host's link, scan and set stay. A guest may attach once the Reset ended, and the next guest
/// hears nothing of the last: its first command's answer is all it hears.
#[test]
fn a_guest_that_goes_is_reset_unheard_and_the_next_hears_nothing_of_it() {
    let (mut rig, host, guest) = linked();
    for stack in [Stack::Host, Stack::Guest] {
        scan_and_advertise(&mut rig, stack);
    }
    assert_eq!(rig.send(Stack::Guest, 0x2011, &entry(PHONE)), vec![0]);
    rig.take_all(Stack::Host);
    rig.take_all(Stack::Guest);
    let before = rig.r.commands.len();
    rig.a.detach_guest();
    assert!(!rig.a.guest_may_attach());
    rig.settle();
    rig.tick();
    assert!(rig.a.guest_may_attach());
    let heard = rig.take_all(Stack::Guest);
    assert!(
        heard.is_empty(),
        "no one hears a guest that went: {heard:02x?}"
    );
    let sent = rig.r.commands[before..].to_vec();
    assert!(!sent.contains(&hci::RESET), "{sent:04x?}");
    assert!(!rig.r.links.contains_key(&guest));
    assert!(rig.r.links.contains_key(&host));
    assert!(rig.a.sets.of(Stack::Guest).is_empty());
    assert!(rig.a.sets.any_enabled(Stack::Host));
    assert_eq!(rig.a.accept.held_by(Stack::Guest), 0);
    assert!(rig.r.scanning());
    assert_eq!(rig.send(Stack::Guest, 0x2011, &entry(WATCH)), vec![0]);
    let heard = rig.take_all(Stack::Guest);
    assert!(
        heard.is_empty(),
        "the next guest's answer alone: {heard:02x?}"
    );
    assert!(rig.r.violations.is_empty(), "{:?}", rig.r.violations);
}

/// A guest that goes mid-command: R's answer to its command on R goes nowhere, its command
/// queued behind it never reaches R, its packet partly read never joins the next guest's
/// bytes, and G's bytes before its view reset are dropped and counted. The next guest's
/// command is answered as from power-on.
#[test]
fn a_guest_that_goes_mid_command_takes_its_commands_and_bytes_with_it() {
    let mut rig = rig();
    let add = |address| Command {
        opcode: 0x2011,
        params: entry(address),
    };
    let version = Command {
        opcode: 0x1001,
        params: Vec::new(),
    }
    .h4();
    let before = rig.r.commands.len();
    rig.a.input(End::Guest, &add(PHONE).h4());
    rig.a.input(End::Guest, &add(WATCH).h4());
    rig.a.input(End::Guest, &version[..2]);
    rig.a.detach_guest();
    rig.a.input(End::Guest, &version);
    assert_eq!(rig.a.count(GUEST_GONE), 1);
    rig.settle();
    assert!(rig.a.guest_may_attach());
    let heard = rig.take_all(Stack::Guest);
    assert!(heard.is_empty(), "{heard:02x?}");
    let sent = rig.r.commands[before..].to_vec();
    let adds = sent.iter().filter(|&&op| op == 0x2011).count();
    assert_eq!(adds, 1, "the command on R alone: {sent:04x?}");
    assert_eq!(rig.a.accept.held_by(Stack::Guest), 0);
    assert_eq!(rig.send(Stack::Guest, 0x1001, &[])[0], 0);
    let heard = rig.take_all(Stack::Guest);
    assert!(
        heard.is_empty(),
        "the next guest's answer alone: {heard:02x?}"
    );
}

/// A guest's identity is the one its model names in its first command on attaching, which no
/// one answers, until the guest goes: the next guest, whose model names none, has none, and its
/// create under its identity is refused.
#[test]
fn a_guests_identity_is_the_one_its_model_names_until_it_goes() {
    let mut rig = Rig::new(Caps::default());
    rig.settle();
    rig.r.air.peers.push(Peer::connectable(0, PHONE));
    rig.a.attach_guest();
    rig.put(Stack::Guest, &sharing::hello(GUEST));
    let heard = rig.take_all(Stack::Guest);
    assert!(heard.is_empty(), "never answered: {heard:02x?}");
    assert_eq!(rig.send(Stack::Guest, 0x2001, &[0xff; 8]), vec![0]);
    let toward_phone = ext_create(0, 0, 0, PHONE);
    assert_eq!(rig.send(Stack::Guest, 0x2043, &toward_phone), vec![0]);
    rig.tick();
    let made = rig.le_events(Stack::Guest);
    assert_eq!((made[0][0], made[0][1]), (0x29, 0), "{made:02x?}");
    rig.a.detach_guest();
    rig.settle();
    rig.tick();
    rig.a.attach_guest();
    assert_eq!(rig.send(Stack::Guest, 0x2001, &[0xff; 8]), vec![0]);
    let refused = rig.send(Stack::Guest, 0x2043, &toward_phone);
    assert_eq!(refused, vec![hci::COMMAND_DISALLOWED]);
    assert_eq!(rig.a.count(NO_IDENTITY), 1);
}

/// A third peer over BR/EDR.
const RADIO: [u8; 6] = [0x31, 0x32, 0x33, 0x34, 0x35, 0x36];

/// Setup Synchronous Connection's parameters on the ACL link `handle`: CVSD, 16-bit samples.
fn setup(handle: u16) -> Vec<u8> {
    let mut p = handle.to_le_bytes().to_vec();
    p.extend_from_slice(&[0x40, 0x1f, 0, 0, 0x40, 0x1f, 0, 0, 0x0c, 0x00]);
    p.extend_from_slice(&[0x60, 0x00, 0x02, 0x3f, 0x03]);
    p
}

/// R's Synchronous Connection Complete for an eSCO link to `peer` on `handle`, CVSD.
fn call(handle: u16, peer: [u8; 6]) -> Vec<u8> {
    let mut p = vec![0];
    p.extend_from_slice(&handle.to_le_bytes());
    p.extend_from_slice(&peer);
    p.extend_from_slice(&[0x02, 0x0c, 0x06, 0x3c, 0x00, 0x3c, 0x00, 0x02]);
    event(hci::SYNC_CONNECTION_COMPLETE, &p)
}

/// The H4 bytes of a SCO packet on `handle`.
fn audio(handle: u16) -> Vec<u8> {
    let mut out = vec![hci::SCO];
    out.extend_from_slice(&handle.to_le_bytes());
    out.extend_from_slice(&[2, 0x55, 0xaa]);
    out
}

/// [`raw`] over R with four SCO buffers, where the guest has a classic link to the headset on
/// 0x0040 with a call on it on 0x0101, and the host a classic link to the speaker on 0x0041
/// with a call on it on 0x0102; every answer taken.
fn both_calling() -> Arbiter {
    let mut a = raw();
    if let Some(claims) = a.claims.as_mut() {
        claims.buffers[5] = 4;
    }
    a.input(End::Guest, &command(0x0405, &create_connection(HEADSET)));
    answer_r(&mut a);
    a.input(End::Real, &connection_complete(0, 0x0040, HEADSET));
    a.input(End::Guest, &command(0x0428, &setup(0x0040)));
    answer_r(&mut a);
    a.input(End::Real, &call(0x0101, HEADSET));
    a.input(End::Real, &connection_complete(0, 0x0041, SPEAKER));
    a.input(End::Host, &command(0x0428, &setup(0x0041)));
    answer_r(&mut a);
    a.input(End::Real, &call(0x0102, SPEAKER));
    drain(&mut a, End::Guest);
    drain(&mut a, End::Host);
    drain(&mut a, End::Real);
    assert_eq!(a.owners.given(0x0101), Some(Stack::Guest));
    a
}

/// The guest's Reset ends its classic link and the call on it, the call first, each with
/// reason 0x15; cancels its classic create on R; ends its inquiry, which the create paused;
/// and takes back its scans, R's going back to none. It hears only its Reset's answer, and the
/// host's link and call stay, their data flowing.
#[test]
fn the_guests_reset_ends_its_classic_and_sco_links_and_its_create_inquiry_and_wishes() {
    let mut a = both_calling();
    a.input(End::Guest, &command(0x0c1a, &[0x03]));
    let sent = answer_r(&mut a);
    assert_eq!(sent, vec![command(0x0c1a, &[0x03])]);
    let inquiry = command(0x0401, &[0x33, 0x8b, 0x9e, 0x08, 0x00]);
    a.input(End::Guest, &inquiry);
    answer_r(&mut a);
    a.input(End::Guest, &command(0x0405, &create_connection(RADIO)));
    let sent = answer_r(&mut a);
    assert_eq!(
        opcodes(&sent),
        vec![0x0402, 0x0405],
        "the create pauses the inquiry"
    );
    drain(&mut a, End::Guest);
    a.input(End::Guest, &command(hci::RESET, &[]));
    let sent = answer_r(&mut a);
    let call_end = command(0x0406, &[0x01, 0x01, POWER_OFF]);
    let link_end = command(0x0406, &[0x40, 0x00, POWER_OFF]);
    let call_at = sent.iter().position(|p| *p == call_end);
    let link_at = sent.iter().position(|p| *p == link_end);
    assert!(call_at < link_at && call_at.is_some(), "{sent:02x?}");
    assert!(sent.contains(&command(0x0408, &RADIO)), "{sent:02x?}");
    assert!(sent.contains(&command(0x0c1a, &[0x00])), "{sent:02x?}");
    for handle in [0x0041_u16, 0x0102] {
        let [lo, hi] = handle.to_le_bytes();
        assert!(
            !sent.contains(&command(0x0406, &[lo, hi, POWER_OFF])),
            "{handle:#06x}"
        );
    }
    assert_eq!(drain(&mut a, End::Guest), vec![reset_done()]);
    a.input(End::Real, &audio(0x0101));
    a.input(End::Real, &audio(0x0102));
    assert!(drain(&mut a, End::Guest).is_empty());
    assert_eq!(drain(&mut a, End::Host), vec![audio(0x0102)]);
    a.input(End::Host, &audio(0x0102));
    assert_eq!(drain(&mut a, End::Real), vec![audio(0x0102)]);
}

/// The host's Reset leaves the guest's classic link and the call on it: neither is
/// disconnected, and the call's data flows both ways.
#[test]
fn the_guests_classic_links_are_untouched_by_the_hosts_reset() {
    let mut a = both_calling();
    a.input(End::Host, &command(hci::RESET, &[]));
    let sent = answer_r(&mut a);
    assert!(
        sent.contains(&command(0x0406, &[0x02, 0x01, POWER_OFF])),
        "{sent:02x?}"
    );
    for handle in [0x0040_u16, 0x0101] {
        let [lo, hi] = handle.to_le_bytes();
        assert!(
            !sent.contains(&command(0x0406, &[lo, hi, POWER_OFF])),
            "{handle:#06x}"
        );
    }
    assert!(drain(&mut a, End::Guest).is_empty());
    a.input(End::Real, &audio(0x0101));
    assert_eq!(drain(&mut a, End::Guest), vec![audio(0x0101)]);
    a.input(End::Guest, &audio(0x0101));
    assert_eq!(drain(&mut a, End::Real), vec![audio(0x0101)]);
}

/// The guest's Reset leaves the host's classic link and the call on it: neither is
/// disconnected, and the call's data flows both ways.
#[test]
fn the_hosts_classic_links_are_untouched_by_the_guests_reset() {
    let mut a = both_calling();
    a.input(End::Guest, &command(hci::RESET, &[]));
    let sent = answer_r(&mut a);
    assert!(
        sent.contains(&command(0x0406, &[0x01, 0x01, POWER_OFF])),
        "{sent:02x?}"
    );
    for handle in [0x0041_u16, 0x0102] {
        let [lo, hi] = handle.to_le_bytes();
        assert!(
            !sent.contains(&command(0x0406, &[lo, hi, POWER_OFF])),
            "{handle:#06x}"
        );
    }
    assert!(drain(&mut a, End::Host).is_empty());
    a.input(End::Real, &audio(0x0102));
    assert_eq!(drain(&mut a, End::Host), vec![audio(0x0102)]);
    a.input(End::Host, &audio(0x0102));
    assert_eq!(drain(&mut a, End::Real), vec![audio(0x0102)]);
}

/// The sleep entry's classic part ends the guest's classic link and the call on it, the call
/// first, each with reason 0x15, and leaves the host's: the guest hears neither Disconnect's
/// answer but hears R's Disconnection Complete for each, and the part is done once R closed
/// both.
#[test]
fn the_classic_sleep_entry_ends_the_guests_links_and_it_hears_them_end() {
    let mut a = both_calling();
    a.classic_sleep_entry();
    a.at(0);
    let sent = answer_r(&mut a);
    assert_eq!(
        sent,
        vec![
            command(0x0406, &[0x01, 0x01, POWER_OFF]),
            command(0x0406, &[0x40, 0x00, POWER_OFF]),
        ]
    );
    assert!(drain(&mut a, End::Guest).is_empty());
    assert!(!a.classic_sleep_ready());
    for handle in [0x0101_u16, 0x0040] {
        let [lo, hi] = handle.to_le_bytes();
        let ended = event(hci::DISCONNECTION_COMPLETE, &[0, lo, hi, 0x16]);
        a.input(End::Real, &ended);
        assert_eq!(drain(&mut a, End::Guest), vec![ended]);
    }
    assert!(a.classic_sleep_ready());
    assert!(drain(&mut a, End::Host).is_empty());
    a.input(End::Real, &audio(0x0102));
    assert_eq!(drain(&mut a, End::Host), vec![audio(0x0102)]);
}

/// A classic link R makes for the guest while the host sleeps, its create having gone before
/// the sleep entry, ends too: the guest hears its Connection Complete and then R's
/// Disconnection Complete, and the sleep entry's classic part waits for that end.
#[test]
fn a_guests_link_made_while_the_host_sleeps_ends_too() {
    let mut a = raw();
    a.input(End::Guest, &command(0x0405, &create_connection(HEADSET)));
    answer_r(&mut a);
    drain(&mut a, End::Guest);
    a.classic_sleep_entry();
    a.at(0);
    assert!(answer_r(&mut a).is_empty());
    assert!(a.classic_sleep_ready());
    let made = connection_complete(0, 0x0040, HEADSET);
    a.input(End::Real, &made);
    assert_eq!(drain(&mut a, End::Guest), vec![made]);
    assert_eq!(
        answer_r(&mut a),
        vec![command(0x0406, &[0x40, 0x00, POWER_OFF])]
    );
    assert!(!a.classic_sleep_ready());
    let ended = event(hci::DISCONNECTION_COMPLETE, &[0, 0x40, 0x00, 0x16]);
    a.input(End::Real, &ended);
    assert_eq!(drain(&mut a, End::Guest), vec![ended]);
    assert!(a.classic_sleep_ready());
}

/// While the host sleeps, the guest's classic create is refused with Command Disallowed and
/// counted, and never reaches R; once the host resumed, it reaches R again.
#[test]
fn a_guests_classic_create_while_the_host_sleeps_is_refused() {
    let mut a = raw();
    a.classic_sleep_entry();
    let create = command(0x0405, &create_connection(HEADSET));
    a.input(End::Guest, &create);
    assert_eq!(
        drain(&mut a, End::Guest),
        vec![hci::command_status(0x0405, hci::COMMAND_DISALLOWED)]
    );
    assert!(a.next_packet(End::Real).is_none());
    assert_eq!(a.count(ASLEEP), 1);
    a.classic_resumed();
    a.input(End::Guest, &create);
    assert_eq!(answer_r(&mut a), vec![create]);
}
