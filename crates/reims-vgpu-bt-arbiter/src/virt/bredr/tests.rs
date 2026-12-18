use std::collections::BTreeMap;

use reims_vgpu_wireless::bluetooth::h4;

use super::{
    ACCEPT_ROUNDS, ACCEPT_TIMEOUT, ALREADY_EXISTS, AUTHENTICATION_COMPLETE, AUTHENTICATION_FAILURE,
    CONNECTION_REQUEST, Classic, EXTENDED_INQUIRY_RESULT, GIAC, INQUIRY_COMPLETE, INQUIRY_RESULT,
    INQUIRY_RESULT_RSSI, IO_CAPABILITY_REQUEST, IO_CAPABILITY_RESPONSE, KEY_MISSING, LIAC,
    LINK_KEY_NOTIFICATION, LINK_KEY_REQUEST, MODE_CHANGE, NUMERIC, PAGE_ROUNDS, PAGE_TIMEOUT,
    PAIRING_NOT_ALLOWED, PASSKEY, PIN_CODE_REQUEST, REMOTE_NAME_COMPLETE, ROLE_CHANGE,
    SIMPLE_PAIRING_COMPLETE, UNSUPPORTED_REMOTE, USER_CONFIRMATION_REQUEST,
    USER_PASSKEY_NOTIFICATION, USER_PASSKEY_REQUEST,
};
use crate::arbiter::Stack;
use crate::hci::{self, Command, Event};
use crate::rig::{Rig, answers, returns};
use crate::virt::{Caps, Frame, Link, Virt};

const SINK: [u8; 6] = [0xc1, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6];
const KEYBOARD: [u8; 6] = [0xe1, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6];
const PAD: [u8; 6] = [0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6];
const KEY: [u8; 16] = [0x5a; 16];
const OTHER_KEY: [u8; 16] = [0xa5; 16];

/// R with `peers` on its air.
fn virt(peers: Vec<Classic>) -> Virt {
    let mut r = Virt::new(Caps::default());
    r.air.classic = peers;
    r
}

/// R's public address.
fn public() -> [u8; 6] {
    Caps::default().public
}

/// The event an H4 packet carries.
fn event(packet: &[u8]) -> Event {
    assert_eq!(packet.first(), Some(&hci::EVENT), "{packet:02x?}");
    Event::parse(&packet[1..])
}

/// An event of `code` with `params`.
fn ev(code: u8, params: &[u8]) -> Event {
    Event {
        code,
        params: params.to_vec(),
    }
}

/// Takes every packet R has for the arbiter, each an event.
fn drain(r: &mut Virt) -> Vec<Event> {
    let mut out = Vec::new();
    while let Some(p) = r.next_packet() {
        out.push(event(&p));
    }
    out
}

/// One round of R's radio: the events it made, in order.
fn round(r: &mut Virt) -> Vec<Event> {
    r.tick();
    drain(r)
}

/// Sends R `opcode` with `params`: its answer's status and return parameters, and the events
/// that came with it, in order.
fn send(r: &mut Virt, opcode: u16, params: &[u8]) -> (Vec<u8>, Vec<Event>) {
    let command = Command {
        opcode,
        params: params.to_vec(),
    };
    r.input(&command.h4());
    let mut got = None;
    let mut events = Vec::new();
    while let Some(p) = r.next_packet() {
        if answers(&p) == Some(opcode) {
            got = Some(returns(&p));
        } else {
            events.push(event(&p));
        }
    }
    let got = got.unwrap_or_else(|| panic!("no answer to {opcode:#06x}"));
    (got, events)
}

/// Sends R a command whose answer comes alone: the answer.
fn ask(r: &mut Virt, opcode: u16, params: &[u8]) -> Vec<u8> {
    let (got, events) = send(r, opcode, params);
    assert!(events.is_empty(), "{opcode:#06x}: {events:02x?}");
    got
}

/// A status and an address: a reply's return parameters, and Simple Pairing Complete's.
fn done(status: u8, peer: [u8; 6]) -> Vec<u8> {
    let mut r = vec![status];
    r.extend_from_slice(&peer);
    r
}

/// Create Connection's parameters: DM1 to DH5, R1, no clock offset, role switch allowed.
fn create(peer: [u8; 6]) -> Vec<u8> {
    let mut p = peer.to_vec();
    p.extend_from_slice(&[0x18, 0xcc, 0x01, 0x00, 0x00, 0x00, 0x01]);
    p
}

/// Accept or Reject Connection Request's parameters: the address, then the role or the reason.
fn respond(peer: [u8; 6], last: u8) -> Vec<u8> {
    let mut p = peer.to_vec();
    p.push(last);
    p
}

/// Inquiry's parameters.
fn inquiry(lap: [u8; 3], length: u8, limit: u8) -> Vec<u8> {
    let mut p = lap.to_vec();
    p.extend_from_slice(&[length, limit]);
    p
}

/// R's Connection Complete for an ACL link to `peer`, unencrypted.
fn completion(status: u8, handle: u16, peer: [u8; 6]) -> Event {
    let [lo, hi] = handle.to_le_bytes();
    let mut p = vec![status, lo, hi];
    p.extend_from_slice(&peer);
    p.extend_from_slice(&[0x01, 0x00]);
    ev(hci::CONNECTION_COMPLETE, &p)
}

/// R's Authentication Complete for `handle`.
fn authenticated(status: u8, handle: u16) -> Event {
    let [lo, hi] = handle.to_le_bytes();
    ev(AUTHENTICATION_COMPLETE, &[status, lo, hi])
}

/// R pages `peer` and the link completes: its handle.
fn connect(r: &mut Virt, peer: [u8; 6]) -> u16 {
    assert_eq!(ask(r, 0x0405, &create(peer)), vec![0]);
    let events = round(r);
    assert_eq!(events.len(), 1, "{events:02x?}");
    assert_eq!(events[0].code, hci::CONNECTION_COMPLETE);
    assert_eq!(events[0].params[0], 0, "{events:02x?}");
    hci::handle_at(&events[0].params, 1)
}

/// The host authenticates `handle` with `key` for `peer`: the status its Authentication
/// Complete carries.
fn authenticate(r: &mut Virt, handle: u16, peer: [u8; 6], key: [u8; 16]) -> u8 {
    let [lo, hi] = handle.to_le_bytes();
    assert_eq!(ask(r, 0x0411, &[lo, hi]), vec![0]);
    assert_eq!(round(r), vec![ev(LINK_KEY_REQUEST, &peer)]);
    let mut reply = peer.to_vec();
    reply.extend_from_slice(&key);
    assert_eq!(ask(r, 0x040b, &reply), done(0, peer));
    let events = round(r);
    assert_eq!(events.len(), 1, "{events:02x?}");
    assert_eq!(events[0].code, AUTHENTICATION_COMPLETE);
    assert_eq!(events[0].params[1..], [lo, hi]);
    events[0].params[0]
}

/// The host has no key for `peer` and pairs on `handle` by secure simple pairing, answering
/// with display and yes-or-no and confirming the number: R's steps checked, and the key it
/// tells the host, which must be of type `kind`.
fn pair(r: &mut Virt, handle: u16, peer: [u8; 6], kind: u8) -> [u8; 16] {
    let [lo, hi] = handle.to_le_bytes();
    let theirs = r.air.classic.iter().find(|c| c.address == peer);
    let io = theirs.unwrap().io;
    assert_eq!(ask(r, 0x0411, &[lo, hi]), vec![0]);
    assert_eq!(round(r), vec![ev(LINK_KEY_REQUEST, &peer)]);
    assert_eq!(ask(r, 0x040c, &peer), done(0, peer));
    assert_eq!(round(r), vec![ev(IO_CAPABILITY_REQUEST, &peer)]);
    let mut reply = peer.to_vec();
    reply.extend_from_slice(&[0x01, 0x00, 0x03]);
    assert_eq!(ask(r, 0x042b, &reply), done(0, peer));
    let mut response = peer.to_vec();
    response.extend_from_slice(&[io, 0x00, 0x04]);
    let mut confirm = peer.to_vec();
    confirm.extend_from_slice(&NUMERIC.to_le_bytes());
    let want = vec![
        ev(IO_CAPABILITY_RESPONSE, &response),
        ev(USER_CONFIRMATION_REQUEST, &confirm),
    ];
    assert_eq!(round(r), want);
    assert_eq!(ask(r, 0x042c, &peer), done(0, peer));
    let events = round(r);
    assert_eq!(events.len(), 3, "{events:02x?}");
    assert_eq!(events[0], ev(SIMPLE_PAIRING_COMPLETE, &done(0, peer)));
    assert_eq!(events[1].code, LINK_KEY_NOTIFICATION);
    assert_eq!(events[1].params.len(), 23);
    assert_eq!(events[1].params[..6], peer);
    assert_eq!(events[1].params[22], kind);
    assert_eq!(events[2], authenticated(0, handle));
    events[1].params[6..22].try_into().unwrap()
}

/// R pages a classic peer for the host's Create Connection: the page is on the air at once,
/// and the link completes at the next round, R its central; a second create to the linked peer
/// gets ACL Connection Already Exists.
#[test]
fn virt_pages_a_classic_peer_and_completes_the_connection() {
    let mut r = virt(vec![Classic::sink(SINK)]);
    assert_eq!(ask(&mut r, 0x0405, &create(SINK)), vec![0]);
    let page = Frame::Page {
        from: public(),
        to: SINK,
    };
    assert_eq!(r.air.log, vec![page]);
    assert_eq!(round(&mut r), vec![completion(0, 0x0040, SINK)]);
    assert_eq!(r.classic_link(SINK), Some(0x0040));
    assert!(r.is_classic(0x0040));
    assert!(r.links[&0x0040].central);
    assert!(!r.classic_authenticated(0x0040));
    assert_eq!(ask(&mut r, 0x0405, &create(SINK)), vec![ALREADY_EXISTS]);
    assert!(round(&mut r).is_empty());
    assert!(r.violations.is_empty(), "{:?}", r.violations);
}

/// R pages one peer at a time, and none while an inquiry runs; a page no peer answers ends in
/// Page Timeout after its rounds.
#[test]
fn virt_pages_one_peer_at_a_time_and_times_out_a_page_no_peer_answers() {
    let mut away = Classic::sink(SINK);
    away.connectable = false;
    let mut r = virt(vec![away, Classic::keyboard(KEYBOARD)]);
    assert_eq!(ask(&mut r, 0x0405, &create(SINK)), vec![0]);
    let disallowed = vec![hci::COMMAND_DISALLOWED];
    assert_eq!(ask(&mut r, 0x0405, &create(KEYBOARD)), disallowed);
    for _ in 1..PAGE_ROUNDS {
        assert!(round(&mut r).is_empty());
    }
    assert_eq!(round(&mut r), vec![completion(PAGE_TIMEOUT, 0, SINK)]);
    assert_eq!(r.classic_link(SINK), None);
    assert!(r.links.is_empty());
    assert_eq!(ask(&mut r, 0x0401, &inquiry(GIAC, 4, 0)), vec![0]);
    assert_eq!(ask(&mut r, 0x0405, &create(KEYBOARD)), disallowed);
    assert_eq!(ask(&mut r, 0x0402, &[]), vec![0]);
    assert_eq!(ask(&mut r, 0x0405, &create(KEYBOARD)), vec![0]);
    assert_eq!(round(&mut r), vec![completion(0, 0x0040, KEYBOARD)]);
}

/// Create Connection Cancel ends R's page to the peer, whose Connection Complete says Unknown
/// Connection Identifier after the cancel's answer; with no page to it, the cancel gets Unknown
/// Connection Identifier itself, or ACL Connection Already Exists where the peer is linked.
#[test]
fn virt_cancels_a_page_and_its_completion_says_unknown_connection() {
    let mut away = Classic::sink(SINK);
    away.connectable = false;
    let mut r = virt(vec![away, Classic::keyboard(KEYBOARD)]);
    assert_eq!(ask(&mut r, 0x0405, &create(SINK)), vec![0]);
    let (got, events) = send(&mut r, 0x0408, &SINK);
    assert_eq!(got, done(0, SINK));
    let cancelled = completion(hci::UNKNOWN_CONNECTION, 0, SINK);
    assert_eq!(events, vec![cancelled]);
    for _ in 0..PAGE_ROUNDS {
        assert!(round(&mut r).is_empty());
    }
    let unknown = done(hci::UNKNOWN_CONNECTION, SINK);
    assert_eq!(ask(&mut r, 0x0408, &SINK), unknown);
    connect(&mut r, KEYBOARD);
    let linked = done(ALREADY_EXISTS, KEYBOARD);
    assert_eq!(ask(&mut r, 0x0408, &KEYBOARD), linked);
}

/// A classic peer's page reaches the host as a Connection Request only while R's page scan is
/// on, and once while it stands; the host's Accept Connection Request that takes the central's
/// role completes the link at the next round, after its Role Change.
#[test]
fn virt_offers_a_peers_page_while_its_page_scan_is_on() {
    let mut r = virt(vec![Classic::keyboard(KEYBOARD)]);
    assert!(!r.classic_pages(KEYBOARD));
    assert!(drain(&mut r).is_empty());
    assert!(r.air.log.is_empty());
    assert_eq!(ask(&mut r, 0x0c1a, &[0x02]), vec![0]);
    assert_eq!(ask(&mut r, 0x0c19, &[]), vec![0, 0x02]);
    assert!(r.classic_pages(KEYBOARD));
    let mut request = KEYBOARD.to_vec();
    request.extend_from_slice(&[0x40, 0x05, 0x00, 0x01]);
    assert_eq!(drain(&mut r), vec![ev(CONNECTION_REQUEST, &request)]);
    let page = Frame::Page {
        from: KEYBOARD,
        to: public(),
    };
    assert_eq!(r.air.log, vec![page]);
    assert!(!r.classic_pages(KEYBOARD), "its offer stands");
    assert!(!r.classic_pages(SINK), "no such peer on the air");
    assert_eq!(ask(&mut r, 0x0409, &respond(KEYBOARD, 0x00)), vec![0]);
    let mut change = done(0, KEYBOARD);
    change.push(0x00);
    let complete = completion(0, 0x0040, KEYBOARD);
    assert_eq!(round(&mut r), vec![ev(ROLE_CHANGE, &change), complete]);
    assert!(r.links[&0x0040].central);
    assert!(r.is_classic(0x0040));
    assert!(!r.classic_pages(KEYBOARD), "linked");
    let unknown = vec![hci::UNKNOWN_CONNECTION];
    assert_eq!(ask(&mut r, 0x0409, &respond(KEYBOARD, 0x01)), unknown);
    assert!(round(&mut r).is_empty());
}

/// A peripheral's role kept by the host's Accept Connection Request needs no Role Change; an
/// offer the host rejects ends with the host's reason at the next round, and one it leaves ends
/// in Connection Accept Timeout Exceeded after its rounds.
#[test]
fn virt_ends_an_offer_the_host_rejects_or_leaves() {
    let peers = vec![
        Classic::keyboard(KEYBOARD),
        Classic::sink(SINK),
        Classic::controller(PAD),
    ];
    let mut r = virt(peers);
    assert_eq!(ask(&mut r, 0x0c1a, &[0x02]), vec![0]);
    assert!(r.classic_pages(PAD));
    drain(&mut r);
    assert_eq!(ask(&mut r, 0x0409, &respond(PAD, 0x01)), vec![0]);
    assert_eq!(round(&mut r), vec![completion(0, 0x0040, PAD)]);
    assert!(!r.links[&0x0040].central);
    assert!(r.classic_pages(KEYBOARD));
    drain(&mut r);
    assert_eq!(ask(&mut r, 0x040a, &respond(KEYBOARD, 0x0f)), vec![0]);
    assert_eq!(round(&mut r), vec![completion(0x0f, 0, KEYBOARD)]);
    assert!(r.classic_pages(SINK));
    drain(&mut r);
    for _ in 1..ACCEPT_ROUNDS {
        assert!(round(&mut r).is_empty());
    }
    let left = completion(ACCEPT_TIMEOUT, 0, SINK);
    assert_eq!(round(&mut r), vec![left]);
    let unknown = vec![hci::UNKNOWN_CONNECTION];
    assert_eq!(ask(&mut r, 0x0409, &respond(SINK, 0x00)), unknown);
    assert_eq!(r.links.len(), 1);
}

/// R authenticates a link with the host's key where the peer holds that key for R's address,
/// and fails with PIN or Key Missing where it holds another; a peer's own authentication asks
/// the host for the key alike, and the host is not told its end.
#[test]
fn virt_authenticates_a_link_with_the_key_its_peer_holds() {
    let mut sink = Classic::sink(SINK);
    sink.keys.insert(public(), KEY);
    let mut r = virt(vec![sink]);
    let handle = connect(&mut r, SINK);
    assert_eq!(authenticate(&mut r, handle, SINK, KEY), 0);
    assert!(r.classic_authenticated(handle));
    let status = authenticate(&mut r, handle, SINK, OTHER_KEY);
    assert_eq!(status, KEY_MISSING);
    assert!(r.classic_authenticates(handle));
    assert_eq!(drain(&mut r), vec![ev(LINK_KEY_REQUEST, &SINK)]);
    assert!(!r.classic_authenticates(handle), "one at a time");
    let mut reply = SINK.to_vec();
    reply.extend_from_slice(&KEY);
    assert_eq!(ask(&mut r, 0x040b, &reply), done(0, SINK));
    assert!(round(&mut r).is_empty());
    assert!(!r.classic_authenticates(0x0041), "no such link");
}

/// Without a key, R pairs by secure simple pairing where the host turned it on: the peer's IO
/// capability, the numeric comparison, then the new key, which the peer keeps for R's address
/// in place of the one it held, of the type the host's secure connections setting makes; the
/// new key then authenticates, and the old one no longer does.
#[test]
fn virt_pairs_by_simple_pairing_and_its_peer_keeps_the_new_key() {
    let mut sink = Classic::sink(SINK);
    sink.keys.insert(public(), KEY);
    let mut r = virt(vec![sink]);
    assert_eq!(ask(&mut r, 0x0c56, &[1]), vec![0]);
    assert_eq!(ask(&mut r, 0x0c55, &[]), vec![0, 1]);
    assert_eq!(ask(&mut r, 0x0c7a, &[1]), vec![0]);
    assert_eq!(ask(&mut r, 0x0c79, &[]), vec![0, 1]);
    let handle = connect(&mut r, SINK);
    let first = pair(&mut r, handle, SINK, 0x07);
    assert_ne!(first, KEY);
    let want = BTreeMap::from([(public(), first)]);
    assert_eq!(r.air.classic[0].keys, want);
    assert_eq!(ask(&mut r, 0x0c7a, &[0]), vec![0]);
    let second = pair(&mut r, handle, SINK, 0x04);
    assert_ne!(second, first);
    let want = BTreeMap::from([(public(), second)]);
    assert_eq!(r.air.classic[0].keys, want);
    assert_eq!(authenticate(&mut r, handle, SINK, first), KEY_MISSING);
    assert_eq!(authenticate(&mut r, handle, SINK, second), 0);
}

/// Where simple pairing is off, R pairs by PIN: the peer's own PIN makes a combination key, a
/// wrong one ends in Authentication Failure, and the host's PIN Code Request Negative Reply in
/// PIN or Key Missing.
#[test]
fn virt_pairs_by_pin_where_simple_pairing_is_off() {
    let mut r = virt(vec![Classic::keyboard(KEYBOARD)]);
    let handle = connect(&mut r, KEYBOARD);
    let [lo, hi] = handle.to_le_bytes();
    let pin = |code: &[u8]| {
        let mut p = KEYBOARD.to_vec();
        p.push(u8::try_from(code.len()).unwrap());
        p.extend_from_slice(code);
        p.resize(23, 0);
        p
    };
    let to_pin = |r: &mut Virt| {
        assert_eq!(ask(r, 0x0411, &[lo, hi]), vec![0]);
        assert_eq!(round(r), vec![ev(LINK_KEY_REQUEST, &KEYBOARD)]);
        assert_eq!(ask(r, 0x040c, &KEYBOARD), done(0, KEYBOARD));
        assert_eq!(round(r), vec![ev(PIN_CODE_REQUEST, &KEYBOARD)]);
    };
    to_pin(&mut r);
    assert_eq!(ask(&mut r, 0x040d, &pin(b"1234")), done(0, KEYBOARD));
    let failed = authenticated(AUTHENTICATION_FAILURE, handle);
    assert_eq!(round(&mut r), vec![failed]);
    to_pin(&mut r);
    assert_eq!(ask(&mut r, 0x040e, &KEYBOARD), done(0, KEYBOARD));
    let missing = authenticated(KEY_MISSING, handle);
    assert_eq!(round(&mut r), vec![missing]);
    assert!(r.air.classic[0].keys.is_empty());
    to_pin(&mut r);
    assert_eq!(ask(&mut r, 0x040d, &pin(b"0000")), done(0, KEYBOARD));
    let events = round(&mut r);
    assert_eq!(events.len(), 2, "{events:02x?}");
    assert_eq!(events[0].code, LINK_KEY_NOTIFICATION);
    assert_eq!(events[0].params[22], 0x00, "a combination key");
    let key: [u8; 16] = events[0].params[6..22].try_into().unwrap();
    assert_eq!(events[1], authenticated(0, handle));
    assert_eq!(r.air.classic[0].keys.get(&public()), Some(&key));
    assert!(r.classic_authenticated(handle));
}

/// A game controller pairs only in its pairing mode, which clears the key it held: before, its
/// pairing ends in Pairing Not Allowed and its key still authenticates; after, its old key is
/// missing and a new pairing makes the one it keeps.
#[test]
fn virt_a_controller_pairs_only_in_its_pairing_mode() {
    let mut pad = Classic::controller(PAD);
    pad.keys.insert(public(), KEY);
    let mut r = virt(vec![pad]);
    assert_eq!(ask(&mut r, 0x0c56, &[1]), vec![0]);
    let handle = connect(&mut r, PAD);
    let [lo, hi] = handle.to_le_bytes();
    assert_eq!(ask(&mut r, 0x0411, &[lo, hi]), vec![0]);
    assert_eq!(round(&mut r), vec![ev(LINK_KEY_REQUEST, &PAD)]);
    assert_eq!(ask(&mut r, 0x040c, &PAD), done(0, PAD));
    assert_eq!(round(&mut r), vec![ev(IO_CAPABILITY_REQUEST, &PAD)]);
    let mut reply = PAD.to_vec();
    reply.extend_from_slice(&[0x01, 0x00, 0x03]);
    assert_eq!(ask(&mut r, 0x042b, &reply), done(0, PAD));
    let refused = vec![
        ev(SIMPLE_PAIRING_COMPLETE, &done(PAIRING_NOT_ALLOWED, PAD)),
        authenticated(PAIRING_NOT_ALLOWED, handle),
    ];
    assert_eq!(round(&mut r), refused);
    assert_eq!(authenticate(&mut r, handle, PAD, KEY), 0);
    r.air.classic[0].pairing_mode();
    assert!(r.air.classic[0].keys.is_empty());
    assert!(r.air.classic[0].discoverable);
    assert_eq!(authenticate(&mut r, handle, PAD, KEY), KEY_MISSING);
    let key = pair(&mut r, handle, PAD, 0x04);
    let want = BTreeMap::from([(public(), key)]);
    assert_eq!(r.air.classic[0].keys, want);
    assert_eq!(authenticate(&mut r, handle, PAD, key), 0);
}

/// Each of the host's pairing replies names its peer: one no link to that peer waits for gets
/// Unknown Connection Identifier, as does Authentication Requested on no classic link; a second
/// Authentication Requested while one runs gets Command Disallowed.
#[test]
fn virt_answers_a_reply_no_link_waits_for_with_unknown_connection() {
    let mut r = virt(vec![Classic::sink(SINK)]);
    let replies = [
        0x040b, 0x040c, 0x040d, 0x040e, 0x042b, 0x042c, 0x042d, 0x0434,
    ];
    let mut params = SINK.to_vec();
    params.resize(23, 0);
    for op in replies {
        let unknown = done(hci::UNKNOWN_CONNECTION, SINK);
        assert_eq!(ask(&mut r, op, &params), unknown, "{op:#06x}");
    }
    let unknown = vec![hci::UNKNOWN_CONNECTION];
    assert_eq!(ask(&mut r, 0x0411, &[0x40, 0x00]), unknown);
    let handle = connect(&mut r, SINK);
    let [lo, hi] = handle.to_le_bytes();
    assert_eq!(ask(&mut r, 0x0411, &[lo, hi]), vec![0]);
    let disallowed = vec![hci::COMMAND_DISALLOWED];
    assert_eq!(ask(&mut r, 0x0411, &[lo, hi]), disallowed);
    assert_eq!(round(&mut r), vec![ev(LINK_KEY_REQUEST, &SINK)]);
    for op in [0x040d, 0x042b, 0x042c] {
        let unknown = done(hci::UNKNOWN_CONNECTION, SINK);
        assert_eq!(ask(&mut r, op, &params), unknown, "{op:#06x}");
    }
    assert_eq!(ask(&mut r, 0x040c, &SINK), done(0, SINK));
    assert_eq!(round(&mut r), vec![ev(PIN_CODE_REQUEST, &SINK)]);
    assert_eq!(ask(&mut r, 0x040e, &SINK), done(0, SINK));
    let missing = authenticated(KEY_MISSING, handle);
    assert_eq!(round(&mut r), vec![missing]);
}

/// R's inquiry reports each discoverable peer once, in the form Write Inquiry Mode set (the
/// limited code only those in limited discoverable mode), up to its limit, and ends with Inquiry
/// Complete after its length or its last response; Inquiry Cancel ends it with no Inquiry
/// Complete, and gets Command Disallowed with no inquiry running.
#[test]
fn virt_inquires_in_the_mode_the_host_set() {
    let mut sink = Classic::sink(SINK);
    sink.discoverable = true;
    let mut keyboard = Classic::keyboard(KEYBOARD);
    keyboard.discoverable = true;
    keyboard.class[1] |= 0x20;
    let mut r = virt(vec![sink, keyboard, Classic::controller(PAD)]);
    let finished = ev(INQUIRY_COMPLETE, &[0]);
    assert_eq!(ask(&mut r, 0x0401, &inquiry(GIAC, 2, 0)), vec![0]);
    let disallowed = vec![hci::COMMAND_DISALLOWED];
    assert_eq!(ask(&mut r, 0x0401, &inquiry(GIAC, 2, 0)), disallowed);
    let mut sink_result = vec![1];
    sink_result.extend_from_slice(&SINK);
    sink_result.extend_from_slice(&[0x01, 0, 0, 0x04, 0x04, 0x24, 0, 0]);
    let mut keyboard_result = vec![1];
    keyboard_result.extend_from_slice(&KEYBOARD);
    keyboard_result.extend_from_slice(&[0x01, 0, 0, 0x40, 0x25, 0x00, 0, 0]);
    let results = vec![
        ev(INQUIRY_RESULT, &sink_result),
        ev(INQUIRY_RESULT, &keyboard_result),
    ];
    assert_eq!(round(&mut r), results);
    assert_eq!(round(&mut r), vec![finished.clone()]);
    assert!(round(&mut r).is_empty());
    assert_eq!(ask(&mut r, 0x0c45, &[1]), vec![0]);
    assert_eq!(ask(&mut r, 0x0c44, &[]), vec![0, 1]);
    assert_eq!(ask(&mut r, 0x0401, &inquiry(LIAC, 1, 0)), vec![0]);
    let mut rssi = vec![1];
    rssi.extend_from_slice(&KEYBOARD);
    rssi.extend_from_slice(&[0x01, 0, 0x40, 0x25, 0x00, 0, 0, 0xc4]);
    let rssi_result = ev(INQUIRY_RESULT_RSSI, &rssi);
    assert_eq!(round(&mut r), [rssi_result, finished.clone()]);
    assert_eq!(ask(&mut r, 0x0c45, &[2]), vec![0]);
    assert_eq!(ask(&mut r, 0x0401, &inquiry(GIAC, 8, 1)), vec![0]);
    let events = round(&mut r);
    assert_eq!(events.len(), 2, "{events:02x?}");
    assert_eq!(events[0].code, EXTENDED_INQUIRY_RESULT);
    assert_eq!(events[0].params.len(), 255);
    assert_eq!(events[0].params[1..7], SINK);
    let eir = [0xc4, 5, 0x09, b's', b'i', b'n', b'k'];
    assert_eq!(events[0].params[14..21], eir);
    assert_eq!(events[1], finished);
    assert_eq!(ask(&mut r, 0x0401, &inquiry(GIAC, 8, 0)), vec![0]);
    assert_eq!(ask(&mut r, 0x0402, &[]), vec![0]);
    assert!(round(&mut r).is_empty());
    assert_eq!(ask(&mut r, 0x0402, &[]), disallowed);
    let invalid = vec![hci::INVALID_PARAMETERS];
    assert_eq!(ask(&mut r, 0x0c45, &[3]), invalid);
    assert_eq!(ask(&mut r, 0x0c44, &[]), vec![0, 2]);
}

/// R's Reset clears its BR/EDR state, its classic links among it; its peers keep the keys they
/// hold, so the key paired before it authenticates after.
#[test]
fn virt_reset_clears_its_bredr_state_and_its_peers_keep_their_keys() {
    let mut r = virt(vec![Classic::sink(SINK)]);
    for (op, value) in [(0x0c1a, 0x03), (0x0c56, 1), (0x0c7a, 1), (0x0c45, 2)] {
        assert_eq!(ask(&mut r, op, &[value]), vec![0], "{op:#06x}");
    }
    let handle = connect(&mut r, SINK);
    let key = pair(&mut r, handle, SINK, 0x07);
    assert_eq!(ask(&mut r, hci::RESET, &[]), vec![0]);
    assert!(!r.is_classic(handle));
    assert_eq!(r.classic_link(SINK), None);
    for op in [0x0c19, 0x0c55, 0x0c79, 0x0c44] {
        assert_eq!(ask(&mut r, op, &[]), vec![0, 0], "{op:#06x}");
    }
    assert_eq!(r.air.classic[0].keys.get(&public()), Some(&key));
    let handle = connect(&mut r, SINK);
    assert_eq!(authenticate(&mut r, handle, SINK, key), 0);
}

/// R holds its classic links' ACL packets in its BR/EDR buffers and its LE links' in its LE
/// buffers, where it has LE buffers of its own; where LE shares the BR/EDR buffers, every link's
/// packets count against them.
#[test]
fn virt_holds_classic_data_in_its_bredr_buffers() {
    let acl = |handle: u16| {
        let mut p = (handle | 0x2000).to_le_bytes().to_vec();
        p.extend_from_slice(&[1, 0, 0xab]);
        h4::packet(hci::ACL, &p)
    };
    for shared in [false, true] {
        let caps = Caps {
            le_buffers: (251, if shared { 0 } else { 2 }),
            acl_buffers: (1021, 2),
            ..Caps::default()
        };
        let mut r = Virt::new(caps);
        r.air.classic.push(Classic::sink(SINK));
        let classic = connect(&mut r, SINK);
        let le = 0x0100;
        let link = Link {
            peer: [0xb1; 6],
            central: true,
        };
        r.links.insert(le, link);
        for handle in [classic, classic, le, le] {
            r.input(&acl(handle));
        }
        let clean = r.violations.is_empty();
        assert_eq!(clean, !shared, "{:?}", r.violations);
        r.input(&acl(le));
        assert!(!r.violations.is_empty(), "{shared}: a third LE packet");
    }
}

/// The host's classic create goes through the arbiter to R, which pages the peer; the link's
/// completion is the host's alone.
#[test]
fn the_hosts_classic_create_pages_through_the_arbiter() {
    let mut rig = Rig::new(Caps::default());
    rig.r.air.classic.push(Classic::sink(SINK));
    assert_eq!(rig.host(0x0405, &create(SINK)), vec![0]);
    let page = Frame::Page {
        from: public(),
        to: SINK,
    };
    assert_eq!(rig.r.air.log, vec![page]);
    rig.tick();
    let complete = completion(0, 0x0040, SINK);
    assert_eq!(rig.events(Stack::Host), vec![complete]);
    assert!(rig.events(Stack::Guest).is_empty());
    assert!(rig.r.is_classic(0x0040));
    assert!(rig.r.violations.is_empty(), "{:?}", rig.r.violations);
}

/// A peer's page that R's connection setup filter names with auto-accept connects with no
/// Connection Request, R the peripheral, or the central after a Role Change where the filter lets
/// the role switch; while filters stand, a page none names is refused, and once they are cleared
/// a page is offered again; a filter of an unknown type, condition or flag is refused.
#[test]
fn virt_auto_accepts_a_page_its_event_filter_names() {
    let peers = vec![
        Classic::keyboard(KEYBOARD),
        Classic::sink(SINK),
        Classic::controller(PAD),
    ];
    let mut r = virt(peers);
    assert_eq!(ask(&mut r, 0x0c1a, &[0x02]), vec![0]);
    let mut by_address = vec![0x02, 0x02];
    by_address.extend_from_slice(&KEYBOARD);
    by_address.push(0x02);
    assert_eq!(ask(&mut r, 0x0c05, &by_address), vec![0]);
    assert!(r.classic_pages(KEYBOARD));
    assert_eq!(drain(&mut r), vec![completion(0, 0x0040, KEYBOARD)]);
    assert!(!r.links[&0x0040].central);
    assert!(!r.classic_pages(SINK), "no filter names it");
    assert!(drain(&mut r).is_empty());
    assert_eq!(r.air.log.len(), 2);
    assert_eq!(ask(&mut r, 0x0c05, &[0x02, 0x00, 0x03]), vec![0]);
    assert!(r.classic_pages(PAD));
    let mut change = done(0, PAD);
    change.push(0x00);
    let events = vec![ev(ROLE_CHANGE, &change), completion(0, 0x0041, PAD)];
    assert_eq!(drain(&mut r), events);
    assert!(r.links[&0x0041].central);
    assert_eq!(ask(&mut r, 0x0c05, &[0x00]), vec![0]);
    assert!(r.classic_pages(SINK));
    assert_eq!(drain(&mut r)[0].code, CONNECTION_REQUEST);
    let invalid = vec![hci::INVALID_PARAMETERS];
    assert_eq!(ask(&mut r, 0x0c05, &[0x03]), invalid);
    assert_eq!(ask(&mut r, 0x0c05, &[0x02, 0x00, 0x04]), invalid);
    assert_eq!(ask(&mut r, 0x0c05, &[0x02, 0x03, 0x01]), invalid);
}

/// R's inquiry result filters keep the results their conditions name, a class under a mask or
/// an address; with none, every discoverable peer is reported.
#[test]
fn virt_filters_inquiry_results_by_its_event_filter() {
    let mut sink = Classic::sink(SINK);
    sink.discoverable = true;
    let mut keyboard = Classic::keyboard(KEYBOARD);
    keyboard.discoverable = true;
    let mut r = virt(vec![sink, keyboard]);
    // The first byte of each address an inquiry of one round reports.
    let reported = |r: &mut Virt| {
        assert_eq!(ask(r, 0x0401, &inquiry(GIAC, 1, 0)), vec![0]);
        let events = round(r);
        assert_eq!(events.last(), Some(&ev(INQUIRY_COMPLETE, &[0])));
        let results = events.iter().filter(|e| e.code == INQUIRY_RESULT);
        results.map(|e| e.params[1]).collect::<Vec<_>>()
    };
    assert_eq!(reported(&mut r), vec![SINK[0], KEYBOARD[0]]);
    let by_class = [0x01, 0x01, 0x40, 0x05, 0x00, 0xff, 0x1f, 0x00];
    assert_eq!(ask(&mut r, 0x0c05, &by_class), vec![0]);
    assert_eq!(reported(&mut r), vec![KEYBOARD[0]]);
    assert_eq!(ask(&mut r, 0x0c05, &[0x00]), vec![0]);
    let mut by_address = vec![0x01, 0x02];
    by_address.extend_from_slice(&SINK);
    assert_eq!(ask(&mut r, 0x0c05, &by_address), vec![0]);
    assert_eq!(reported(&mut r), vec![SINK[0]]);
}

/// R's Remote Name Request pages a peer it has no link to and answers its name at the next
/// round, or Page Timeout after the page's rounds where the peer does not answer; a second
/// request to the peer while one runs gets Command Disallowed, and a cancel ends a request with
/// Unknown Connection Identifier.
#[test]
fn virt_answers_remote_name_requests() {
    let mut r = virt(vec![Classic::sink(SINK)]);
    let request = |peer: [u8; 6]| {
        let mut p = peer.to_vec();
        p.extend_from_slice(&[0x01, 0x00, 0x00, 0x00]);
        p
    };
    let named = |status: u8, peer: [u8; 6], name: &[u8]| {
        let mut p = done(status, peer);
        p.extend_from_slice(name);
        p.resize(255, 0);
        ev(REMOTE_NAME_COMPLETE, &p)
    };
    assert_eq!(ask(&mut r, 0x0419, &request(SINK)), vec![0]);
    let disallowed = vec![hci::COMMAND_DISALLOWED];
    assert_eq!(ask(&mut r, 0x0419, &request(SINK)), disallowed);
    let page = Frame::Page {
        from: public(),
        to: SINK,
    };
    assert_eq!(r.air.log, vec![page]);
    assert_eq!(round(&mut r), vec![named(0, SINK, b"sink")]);
    assert_eq!(ask(&mut r, 0x0419, &request(PAD)), vec![0]);
    for _ in 1..PAGE_ROUNDS {
        assert!(round(&mut r).is_empty());
    }
    assert_eq!(round(&mut r), vec![named(PAGE_TIMEOUT, PAD, &[])]);
    assert_eq!(ask(&mut r, 0x0419, &request(PAD)), vec![0]);
    let (got, events) = send(&mut r, 0x041a, &PAD);
    assert_eq!(got, done(0, PAD));
    assert_eq!(events, vec![named(hci::UNKNOWN_CONNECTION, PAD, &[])]);
    assert!(round(&mut r).is_empty());
    let unknown = done(hci::UNKNOWN_CONNECTION, PAD);
    assert_eq!(ask(&mut r, 0x041a, &PAD), unknown);
    let handle = connect(&mut r, SINK);
    let pages = r.air.log.len();
    assert_eq!(ask(&mut r, 0x0419, &request(SINK)), vec![0]);
    assert_eq!(r.air.log.len(), pages, "no page over a link");
    assert_eq!(round(&mut r), vec![named(0, SINK, b"sink")]);
    assert!(r.is_classic(handle));
}

/// The host's Switch Role changes the classic link's role at the next round (Role Change), and
/// Role Discovery answers it; a switch to the role the link has gets Command Disallowed, one
/// toward a peer with no link Unknown Connection Identifier, and an unknown role Invalid HCI
/// Command Parameters.
#[test]
fn virt_switches_roles_on_the_hosts_command() {
    let mut r = virt(vec![Classic::sink(SINK)]);
    let handle = connect(&mut r, SINK);
    let [lo, hi] = handle.to_le_bytes();
    assert_eq!(ask(&mut r, 0x0809, &[lo, hi]), vec![0, lo, hi, 0x00]);
    assert_eq!(ask(&mut r, 0x080b, &respond(SINK, 0x01)), vec![0]);
    let mut change = done(0, SINK);
    change.push(0x01);
    assert_eq!(round(&mut r), vec![ev(ROLE_CHANGE, &change)]);
    assert_eq!(ask(&mut r, 0x0809, &[lo, hi]), vec![0, lo, hi, 0x01]);
    let disallowed = vec![hci::COMMAND_DISALLOWED];
    assert_eq!(ask(&mut r, 0x080b, &respond(SINK, 0x01)), disallowed);
    let unknown = vec![hci::UNKNOWN_CONNECTION];
    assert_eq!(ask(&mut r, 0x080b, &respond(PAD, 0x00)), unknown);
    let invalid = vec![hci::INVALID_PARAMETERS];
    assert_eq!(ask(&mut r, 0x080b, &respond(SINK, 0x02)), invalid);
    let none = vec![hci::UNKNOWN_CONNECTION, 0x41, 0x00, 0];
    assert_eq!(ask(&mut r, 0x0809, &[0x41, 0x00]), none);
}

/// The host's Sniff Mode puts a classic link in sniff mode at its maximum interval at the next
/// round (Mode Change), and Exit Sniff Mode takes it back to active mode, each refused where the
/// link is in that mode already; an empty interval range gets Invalid HCI Command Parameters. A
/// peer's own sniff or role switch request is taken only where the link's policy enables it, and
/// a new link takes the default policy.
#[test]
fn virt_sniffs_on_the_hosts_command_and_the_peers_by_link_policy() {
    let mut r = virt(vec![Classic::keyboard(KEYBOARD), Classic::sink(SINK)]);
    let handle = connect(&mut r, KEYBOARD);
    let [lo, hi] = handle.to_le_bytes();
    let sniff = |max: u16, min: u16| {
        let mut p = vec![lo, hi];
        for v in [max, min, 4, 1] {
            p.extend_from_slice(&v.to_le_bytes());
        }
        p
    };
    let mode = |m: u8, interval: u16| {
        let [a, b] = interval.to_le_bytes();
        ev(MODE_CHANGE, &[0, lo, hi, m, a, b])
    };
    assert_eq!(ask(&mut r, 0x0803, &sniff(0x0320, 0x0010)), vec![0]);
    assert_eq!(round(&mut r), vec![mode(0x02, 0x0320)]);
    let disallowed = vec![hci::COMMAND_DISALLOWED];
    assert_eq!(ask(&mut r, 0x0803, &sniff(0x0320, 0x0010)), disallowed);
    assert_eq!(ask(&mut r, 0x0804, &[lo, hi]), vec![0]);
    assert_eq!(round(&mut r), vec![mode(0x00, 0)]);
    assert_eq!(ask(&mut r, 0x0804, &[lo, hi]), disallowed);
    let invalid = vec![hci::INVALID_PARAMETERS];
    assert_eq!(ask(&mut r, 0x0803, &sniff(0x0010, 0x0320)), invalid);
    assert!(!r.classic_sniffs(handle, 0x0320), "its policy is none");
    assert!(!r.classic_switches(handle));
    let written = vec![0, lo, hi];
    assert_eq!(ask(&mut r, 0x080d, &[lo, hi, 0x05, 0x00]), written);
    let policy = vec![0, lo, hi, 0x05, 0x00];
    assert_eq!(ask(&mut r, 0x080c, &[lo, hi]), policy);
    assert!(r.classic_sniffs(handle, 0x0320));
    assert_eq!(drain(&mut r), vec![mode(0x02, 0x0320)]);
    assert!(r.classic_switches(handle));
    let mut change = done(0, KEYBOARD);
    change.push(0x01);
    assert_eq!(drain(&mut r), vec![ev(ROLE_CHANGE, &change)]);
    assert_eq!(ask(&mut r, 0x080f, &[0x04, 0x00]), vec![0]);
    assert_eq!(ask(&mut r, 0x080e, &[]), vec![0, 0x04, 0x00]);
    let second = connect(&mut r, SINK);
    let [lo, hi] = second.to_le_bytes();
    let policy = vec![0, lo, hi, 0x04, 0x00];
    assert_eq!(ask(&mut r, 0x080c, &[lo, hi]), policy);
}

/// Set Connection Encryption needs an authenticated classic link: on one, encryption goes on at
/// the next round, with AES-CCM where the host's and the peer's secure connections support are
/// both on and with E0 else, and goes off again; on a link not authenticated it gets Command
/// Disallowed.
#[test]
fn virt_encrypts_only_an_authenticated_link() {
    let ours = public();
    let mut sink = Classic::sink(SINK);
    sink.keys.insert(ours, KEY);
    let mut keyboard = Classic::keyboard(KEYBOARD);
    keyboard.keys.insert(ours, KEY);
    let mut r = virt(vec![sink, keyboard]);
    assert_eq!(ask(&mut r, 0x0c7a, &[1]), vec![0]);
    for (peer, kind) in [(SINK, 0x02), (KEYBOARD, 0x01)] {
        let handle = connect(&mut r, peer);
        let [lo, hi] = handle.to_le_bytes();
        let disallowed = vec![hci::COMMAND_DISALLOWED];
        assert_eq!(ask(&mut r, 0x0413, &[lo, hi, 1]), disallowed);
        assert_eq!(authenticate(&mut r, handle, peer, KEY), 0);
        assert_eq!(ask(&mut r, 0x0413, &[lo, hi, 1]), vec![0]);
        let on = ev(hci::ENCRYPTION_CHANGE, &[0, lo, hi, kind]);
        assert_eq!(round(&mut r), vec![on]);
        assert_eq!(ask(&mut r, 0x0413, &[lo, hi, 0]), vec![0]);
        let off = ev(hci::ENCRYPTION_CHANGE, &[0, lo, hi, 0]);
        assert_eq!(round(&mut r), vec![off]);
    }
    let unknown = vec![hci::UNKNOWN_CONNECTION];
    assert_eq!(ask(&mut r, 0x0413, &[0x50, 0x00, 1]), unknown);
}

/// Secure simple pairing takes its association model from the host's IO capability and the
/// peer's: a host that types, against a keyboard, gets User Passkey Request and pairs only with
/// the passkey the keyboard's user types; a host that shows, against a keyboard, gets User
/// Passkey Notification and pairs once the keyboard has typed it; both make an authenticated
/// key, and a peer with no input or output pairs by Just Works with an unauthenticated one.
#[test]
fn virt_pairs_by_passkey_as_the_io_capabilities_ask() {
    let mut r = virt(vec![Classic::keyboard(KEYBOARD), Classic::sink(SINK)]);
    assert_eq!(ask(&mut r, 0x0c56, &[1]), vec![0]);
    let handle = connect(&mut r, KEYBOARD);
    let [lo, hi] = handle.to_le_bytes();
    // The steps up to the host's IO capability `io`, checked: the events after R's response.
    let to_io = |r: &mut Virt, io: u8| {
        assert_eq!(ask(r, 0x0411, &[lo, hi]), vec![0]);
        assert_eq!(round(r), vec![ev(LINK_KEY_REQUEST, &KEYBOARD)]);
        assert_eq!(ask(r, 0x040c, &KEYBOARD), done(0, KEYBOARD));
        assert_eq!(round(r), vec![ev(IO_CAPABILITY_REQUEST, &KEYBOARD)]);
        let mut reply = KEYBOARD.to_vec();
        reply.extend_from_slice(&[io, 0x00, 0x03]);
        assert_eq!(ask(r, 0x042b, &reply), done(0, KEYBOARD));
        let events = round(r);
        let mut response = KEYBOARD.to_vec();
        response.extend_from_slice(&[0x02, 0x00, 0x04]);
        assert_eq!(events[0], ev(IO_CAPABILITY_RESPONSE, &response));
        events[1..].to_vec()
    };
    let passkey = |value: u32| {
        let mut p = KEYBOARD.to_vec();
        p.extend_from_slice(&value.to_le_bytes());
        p
    };
    let asked = vec![ev(USER_PASSKEY_REQUEST, &KEYBOARD)];
    let refused = done(AUTHENTICATION_FAILURE, KEYBOARD);
    let failed = vec![
        ev(SIMPLE_PAIRING_COMPLETE, &refused),
        authenticated(AUTHENTICATION_FAILURE, handle),
    ];
    assert_eq!(to_io(&mut r, 0x02), asked);
    let wrong = passkey(PASSKEY ^ 1);
    assert_eq!(ask(&mut r, 0x042e, &wrong), done(0, KEYBOARD));
    assert_eq!(round(&mut r), failed);
    assert_eq!(to_io(&mut r, 0x02), asked);
    assert_eq!(ask(&mut r, 0x042f, &KEYBOARD), done(0, KEYBOARD));
    assert_eq!(round(&mut r), failed);
    assert_eq!(to_io(&mut r, 0x02), asked);
    let right = passkey(PASSKEY);
    assert_eq!(ask(&mut r, 0x042e, &right), done(0, KEYBOARD));
    let paired = ev(SIMPLE_PAIRING_COMPLETE, &done(0, KEYBOARD));
    let events = round(&mut r);
    assert_eq!(events.len(), 3, "{events:02x?}");
    assert_eq!(events[0], paired);
    assert_eq!(events[1].params[22], 0x05, "an authenticated P-192 key");
    assert_eq!(events[2], authenticated(0, handle));
    let mut shown = KEYBOARD.to_vec();
    shown.extend_from_slice(&PASSKEY.to_le_bytes());
    let notified = vec![ev(USER_PASSKEY_NOTIFICATION, &shown)];
    assert_eq!(to_io(&mut r, 0x01), notified);
    let events = round(&mut r);
    assert_eq!(events.len(), 3, "{events:02x?}");
    assert_eq!(events[0], paired);
    assert_eq!(events[1].params[22], 0x05);
    assert_eq!(events[2], authenticated(0, handle));
    let sink = connect(&mut r, SINK);
    pair(&mut r, sink, SINK, 0x04);
}

/// Setup Synchronous Connection's parameters on link `handle`: voice setting `voice`, packet
/// types `types`.
fn setup(handle: u16, voice: u16, types: u16) -> Vec<u8> {
    let mut p = handle.to_le_bytes().to_vec();
    p.extend_from_slice(&[0x40, 0x1f, 0, 0, 0x40, 0x1f, 0, 0, 0x0d, 0x00]);
    p.extend_from_slice(&voice.to_le_bytes());
    p.push(0x02);
    p.extend_from_slice(&types.to_le_bytes());
    p
}

/// R's Synchronous Connection Complete for an opened eSCO link on `handle` to `peer`, with the
/// air mode `air`.
fn call(handle: u16, peer: [u8; 6], air: u8) -> Event {
    let [lo, hi] = handle.to_le_bytes();
    let mut p = vec![0, lo, hi];
    p.extend_from_slice(&peer);
    p.extend_from_slice(&[0x02, 0x0c, 0x06, 0x3c, 0x00, 0x3c, 0x00, air]);
    ev(hci::SYNC_CONNECTION_COMPLETE, &p)
}

/// R's Synchronous Connection Complete for a call to `peer` that failed with `status`.
fn no_call(status: u8, peer: [u8; 6], air: u8) -> Event {
    let mut p = vec![status, 0, 0];
    p.extend_from_slice(&peer);
    p.extend_from_slice(&[0x02, 0, 0, 0, 0, 0, 0, air]);
    ev(hci::SYNC_CONNECTION_COMPLETE, &p)
}

/// The host's Setup Synchronous Connection, and its enhanced form, open an eSCO link to a peer
/// that takes calls at the next round, with the air mode the voice setting or the coding format
/// names; the link carries SCO data both ways and no ACL data. A peer that takes no call ends
/// the setup with Unsupported Remote Feature, and SCO data on a handle that is not a synchronous
/// link's is a violation.
#[test]
fn virt_opens_a_call_on_the_hosts_setup_and_carries_its_data() {
    let mut r = virt(vec![Classic::sink(SINK), Classic::keyboard(KEYBOARD)]);
    let acl = connect(&mut r, SINK);
    assert_eq!(ask(&mut r, 0x0428, &setup(acl, 0x0060, 0x003f)), vec![0]);
    assert_eq!(round(&mut r), vec![call(0x0041, SINK, 0x02)]);
    let sco = |handle: u16, payload: &[u8]| {
        let mut p = handle.to_le_bytes().to_vec();
        p.push(u8::try_from(payload.len()).unwrap());
        p.extend_from_slice(payload);
        h4::packet(hci::SCO, &p)
    };
    r.input(&sco(0x0041, &[1, 2, 3]));
    assert_eq!(r.sco_data.pop_front(), Some((0x0041, vec![1, 2, 3])));
    assert!(r.peer_sends_sco(0x0041, &[4, 5]));
    assert_eq!(r.next_packet(), Some(sco(0x0041, &[4, 5])));
    assert!(!r.peer_sends_sco(acl, &[4, 5]), "not a synchronous link");
    assert!(r.violations.is_empty(), "{:?}", r.violations);
    let mut enhanced = acl.to_le_bytes().to_vec();
    enhanced.resize(59, 0);
    enhanced[10] = 0x05;
    enhanced[56] = 0x38;
    assert_eq!(ask(&mut r, 0x043d, &enhanced), vec![0]);
    assert_eq!(round(&mut r), vec![call(0x0042, SINK, 0x03)]);
    let keyboard = connect(&mut r, KEYBOARD);
    let to_keyboard = setup(keyboard, 0x0060, 0x003f);
    assert_eq!(ask(&mut r, 0x0428, &to_keyboard), vec![0]);
    let refused = no_call(UNSUPPORTED_REMOTE, KEYBOARD, 0x02);
    assert_eq!(round(&mut r), vec![refused]);
    let unknown = vec![hci::UNKNOWN_CONNECTION];
    let to_none = setup(0x0050, 0x0060, 0x003f);
    assert_eq!(ask(&mut r, 0x0428, &to_none), unknown);
    r.input(&sco(keyboard, &[1]));
    assert_eq!(r.violations.len(), 1, "{:?}", r.violations);
    let acl_on_sco = h4::packet(hci::ACL, &[0x41, 0x20, 1, 0, 0xab]);
    r.input(&acl_on_sco);
    assert_eq!(r.violations.len(), 2, "{:?}", r.violations);
}

/// A peer sends no ACL data on a synchronous link's handle, as the host may send it none; the
/// classic link under it carries the peer's ACL data as before.
#[test]
fn virt_carries_no_peer_acl_on_a_synchronous_link() {
    let mut r = virt(vec![Classic::sink(SINK)]);
    let acl = connect(&mut r, SINK);
    assert_eq!(ask(&mut r, 0x0428, &setup(acl, 0x0060, 0x003f)), vec![0]);
    let sco = round(&mut r);
    let handle = hci::handle_at(&sco[0].params, 1);
    assert!(!r.peer_sends(handle, &[1, 2]));
    assert_eq!(r.next_packet(), None);
    assert!(r.peer_sends(acl, &[1, 2]));
    let [lo, hi] = (acl | 0x2000).to_le_bytes();
    let packet = h4::packet(hci::ACL, &[lo, hi, 2, 0, 1, 2]);
    assert_eq!(r.next_packet(), Some(packet));
}

/// A classic link's Disconnect ends its synchronous links first, each with its Disconnection
/// Complete before the link's, as the peer's leaving does.
#[test]
fn virt_ends_its_calls_before_the_link_they_ride_on() {
    let mut r = virt(vec![Classic::sink(SINK)]);
    let acl = connect(&mut r, SINK);
    for _ in 0..2 {
        assert_eq!(ask(&mut r, 0x0428, &setup(acl, 0x0060, 0x003f)), vec![0]);
        round(&mut r);
    }
    let [lo, hi] = acl.to_le_bytes();
    assert_eq!(ask(&mut r, 0x0406, &[lo, hi, 0x13]), vec![0]);
    let ended = |handle: u16, reason: u8| {
        let [lo, hi] = handle.to_le_bytes();
        ev(hci::DISCONNECTION_COMPLETE, &[0, lo, hi, reason])
    };
    let events = vec![ended(0x0041, 0x16), ended(0x0042, 0x16), ended(acl, 0x16)];
    assert_eq!(round(&mut r), events);
    assert!(r.links.is_empty());
    let acl = connect(&mut r, SINK);
    assert_eq!(ask(&mut r, 0x0428, &setup(acl, 0x0060, 0x003f)), vec![0]);
    let sco = round(&mut r);
    let handle = hci::handle_at(&sco[0].params, 1);
    r.peer_disconnects(acl);
    let events = vec![ended(handle, 0x13), ended(acl, 0x13)];
    assert_eq!(drain(&mut r), events);
    assert!(!r.peer_sends_sco(handle, &[1]));
}

/// A peer's call reaches the host as a Connection Request for an eSCO link, once while it
/// stands; the host's Accept Synchronous Connection Request opens it at the next round with the
/// air mode of its voice setting, and its Reject ends it with its reason; a call the host leaves
/// ends in Connection Accept Timeout Exceeded. A peer with no classic link, or one that takes no
/// call, does not call.
#[test]
fn virt_offers_a_peers_call_and_the_host_answers_it() {
    let mut r = virt(vec![Classic::sink(SINK), Classic::keyboard(KEYBOARD)]);
    assert!(!r.classic_calls(SINK, true), "no classic link");
    connect(&mut r, SINK);
    connect(&mut r, KEYBOARD);
    assert!(!r.classic_calls(KEYBOARD, true), "it takes no call");
    assert!(r.classic_calls(SINK, true));
    let mut request = SINK.to_vec();
    request.extend_from_slice(&[0x04, 0x04, 0x24, 0x02]);
    assert_eq!(drain(&mut r), vec![ev(CONNECTION_REQUEST, &request)]);
    assert!(!r.classic_calls(SINK, true), "its call stands");
    let answer = |voice: u16| {
        let mut p = SINK.to_vec();
        p.extend_from_slice(&[0x40, 0x1f, 0, 0, 0x40, 0x1f, 0, 0, 0x0d, 0x00]);
        p.extend_from_slice(&voice.to_le_bytes());
        p.extend_from_slice(&[0x02, 0x3f, 0x00]);
        p
    };
    assert_eq!(ask(&mut r, 0x0429, &answer(0x0063)), vec![0]);
    assert_eq!(round(&mut r), vec![call(0x0042, SINK, 0x03)]);
    let unknown = vec![hci::UNKNOWN_CONNECTION];
    assert_eq!(ask(&mut r, 0x0429, &answer(0x0063)), unknown);
    assert!(r.classic_calls(SINK, true));
    drain(&mut r);
    assert_eq!(ask(&mut r, 0x042a, &respond(SINK, 0x0d)), vec![0]);
    assert_eq!(round(&mut r), vec![no_call(0x0d, SINK, 0)]);
    assert!(r.classic_calls(SINK, true));
    drain(&mut r);
    for _ in 1..ACCEPT_ROUNDS {
        assert!(round(&mut r).is_empty());
    }
    assert_eq!(round(&mut r), vec![no_call(ACCEPT_TIMEOUT, SINK, 0)]);
}

/// R holds a classic peer's ACL packets past the number it takes a round, the sink's two, and
/// completes the rest in the rounds after; a peer with no set number takes every packet held.
#[test]
fn virt_completes_a_sinks_acl_at_its_rate() {
    let mut r = virt(vec![Classic::sink(SINK), Classic::keyboard(KEYBOARD)]);
    let sink = connect(&mut r, SINK);
    let keyboard = connect(&mut r, KEYBOARD);
    let acl = |handle: u16| {
        let mut p = (handle | 0x2000).to_le_bytes().to_vec();
        p.extend_from_slice(&[1, 0, 0xab]);
        h4::packet(hci::ACL, &p)
    };
    let completed = |pairs: &[(u16, u16)]| {
        let mut p = vec![u8::try_from(pairs.len()).unwrap()];
        for (handle, n) in pairs {
            p.extend_from_slice(&handle.to_le_bytes());
            p.extend_from_slice(&n.to_le_bytes());
        }
        ev(hci::NUMBER_OF_COMPLETED_PACKETS, &p)
    };
    for _ in 0..5 {
        r.input(&acl(sink));
    }
    for _ in 0..3 {
        r.input(&acl(keyboard));
    }
    let both = completed(&[(sink, 2), (keyboard, 3)]);
    assert_eq!(round(&mut r), vec![both]);
    assert_eq!(r.held_on(sink), 3);
    assert_eq!(round(&mut r), vec![completed(&[(sink, 2)])]);
    assert_eq!(round(&mut r), vec![completed(&[(sink, 1)])]);
    assert!(round(&mut r).is_empty());
    assert_eq!(r.held_on(sink), 0);
}
