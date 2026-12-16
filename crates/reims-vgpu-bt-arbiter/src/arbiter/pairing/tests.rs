use super::{GUEST_AWAY, MAX_PROBES, NOWHERE, PAIRING_REFUSED, PROBE_MS, PROBES_FULL, UNANSWERED};
use crate::arbiter::{Arbiter, Config, End, Stack};
use crate::hci;
use crate::records::Records;
use crate::rig::Rig;
use crate::virt::Caps;

/// The guest's identity: a static random address.
const GUEST: [u8; 6] = [0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0xcf];
/// Another VM's guest identity.
const OTHER: [u8; 6] = [0x1a, 0x1b, 0x1c, 0x1d, 0x1e, 0xdf];
/// Peers over BR/EDR.
const HEADSET: [u8; 6] = [0x11, 0x12, 0x13, 0x14, 0x15, 0x16];
const SPEAKER: [u8; 6] = [0x21, 0x22, 0x23, 0x24, 0x25, 0x26];
const KEYBOARD: [u8; 6] = [0x31, 0x32, 0x33, 0x34, 0x35, 0x36];
const PHONE: [u8; 6] = [0x41, 0x42, 0x43, 0x44, 0x45, 0x46];
/// The runner's random bytes for the records' hash.
const SEED: [u8; 16] = [
    0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe, 0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef,
];
/// Link keys.
const HOST_KEY: [u8; 16] = [0x5a; 16];
const NEW_HOST_KEY: [u8; 16] = [0x6b; 16];
const GUEST_KEY: [u8; 16] = [0x7c; 16];

/// The arbiter made with `config`, its init of R ended, its records new from [`SEED`].
fn raw_with(config: Config) -> Arbiter {
    let mut rig = Rig::with(config, Caps::default());
    rig.settle();
    assert!(rig.a.ready());
    rig.a.load_records(Records::new(SEED));
    rig.a
}

/// [`raw_with`] the guest's identity, where the guest wrote page scan on, so that a request
/// decided for it is offered to it, not rejected.
fn raw() -> Arbiter {
    let config = Config {
        guest_address: Some(GUEST),
        ..Config::default()
    };
    let mut a = raw_with(config);
    a.input(End::Guest, &command(0x0c1a, &[0x02]));
    answer_r(&mut a);
    drain(&mut a, End::Guest);
    a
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

/// The H4 bytes of a Command Status for `opcode` with `status`, allowing one command.
fn status(opcode: u16, status: u8) -> Vec<u8> {
    hci::command_status(opcode, status)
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

/// The H4 bytes of R's event `code` naming `peer` first, then `rest`.
fn about(code: u8, peer: [u8; 6], rest: &[u8]) -> Vec<u8> {
    let mut p = peer.to_vec();
    p.extend_from_slice(rest);
    event(code, &p)
}

/// The H4 bytes of a command `opcode` naming `peer` first, then `rest`.
fn naming(opcode: u16, peer: [u8; 6], rest: &[u8]) -> Vec<u8> {
    let mut p = peer.to_vec();
    p.extend_from_slice(rest);
    command(opcode, &p)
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

/// The H4 bytes of R's Disconnection Complete of success for `handle`.
fn disconnected(handle: u16) -> Vec<u8> {
    let [lo, hi] = handle.to_le_bytes();
    event(hci::DISCONNECTION_COMPLETE, &[0, lo, hi, 0x13])
}

/// The H4 bytes of R's Connection Request from `peer` for an ACL link.
fn connection_request(peer: [u8; 6]) -> Vec<u8> {
    about(hci::CONNECTION_REQUEST, peer, &[0x04, 0x04, 0x24, 0x01])
}

/// The H4 bytes of R's Link Key Request for `peer`, which is also the probe H hears.
fn key_request(peer: [u8; 6]) -> Vec<u8> {
    about(hci::LINK_KEY_REQUEST, peer, &[])
}

/// The H4 bytes of R's Link Key Notification of `key` for `peer`.
fn key_notification(peer: [u8; 6], key: [u8; 16]) -> Vec<u8> {
    let mut p = key.to_vec();
    p.push(0x04);
    about(hci::LINK_KEY_NOTIFICATION, peer, &p)
}

/// The H4 bytes of a Link Key Request Reply with `key` for `peer`.
fn key_reply(peer: [u8; 6], key: [u8; 16]) -> Vec<u8> {
    naming(0x040b, peer, &key)
}

/// The H4 bytes of a Link Key Request Negative Reply for `peer`.
fn negative(peer: [u8; 6]) -> Vec<u8> {
    naming(0x040c, peer, &[])
}

/// The H4 bytes of the Command Complete of success for `opcode` naming `peer`, as R answers a
/// reply naming a peer.
fn replied(opcode: u16, peer: [u8; 6]) -> Vec<u8> {
    let mut returns = vec![hci::SUCCESS];
    returns.extend_from_slice(&peer);
    hci::command_complete(opcode, &returns)
}

/// The H4 bytes of the Reset's Command Complete.
fn reset_done() -> Vec<u8> {
    event(hci::COMMAND_COMPLETE, &[1, 0x03, 0x0c, 0])
}

/// The host resets, and hears its Reset's answer and the liveness probe.
fn host_reset(a: &mut Arbiter) {
    a.input(End::Host, &command(hci::RESET, &[]));
    answer_r(a);
    let heard = drain(a, End::Host);
    assert_eq!(heard, vec![reset_done(), key_request(NOWHERE)]);
}

/// [`raw`] where H reset and answered the liveness probe: it is under mgmt.
fn under_mgmt() -> Arbiter {
    let mut a = raw();
    host_reset(&mut a);
    a.input(End::Host, &negative(NOWHERE));
    let heard = drain(&mut a, End::Host);
    assert_eq!(heard, vec![replied(0x040c, NOWHERE)]);
    a
}

/// The guest named `identity` holds `peer`'s key, H holding `host_key` at its claim.
fn claimed(a: &mut Arbiter, identity: [u8; 6], peer: [u8; 6], host_key: Option<[u8; 16]>) {
    let mut records = a.records().clone();
    let key = host_key.map(|k| records.hash(&k));
    records.guest_paired(identity, peer, key);
    a.load_records(records);
}

/// The guest's create makes its link to `peer` on `handle`, every answer taken.
fn guest_link(a: &mut Arbiter, peer: [u8; 6], handle: u16) {
    let mut p = peer.to_vec();
    p.extend_from_slice(&[0x18, 0xcc, 0x01, 0x00, 0x00, 0x00, 0x01]);
    a.input(End::Guest, &command(0x0405, &p));
    answer_r(a);
    a.input(End::Real, &connection_complete(0, handle, peer));
    drain(a, End::Guest);
}

/// R makes the host's link to `peer` on `handle` with no request, as the host's suspend filter
/// accepts one itself.
fn host_link(a: &mut Arbiter, peer: [u8; 6], handle: u16) {
    a.input(End::Real, &connection_complete(0, handle, peer));
    assert_eq!(drain(a, End::Host).len(), 1);
}

/// The guest writes inquiry and page scan on: it is discoverable.
fn guest_discoverable(a: &mut Arbiter) {
    a.input(End::Guest, &command(0x0c1a, &[0x03]));
    answer_r(a);
    drain(a, End::Guest);
}

/// H's Reset is followed by the liveness probe, the all-zero address's Link Key Request, and
/// H's Negative Reply to it, as each of H's replies to a probe, never reaches R: H is answered
/// with a Command Complete of success, as R answers one. A probe for a peer the guest claims
/// is taken alike, H's Link Key Request Reply with its key included.
#[test]
fn the_probes_answer_never_reaches_r_and_is_answered_to_h() {
    let mut a = under_mgmt();
    assert!(a.next_packet(End::Real).is_none());
    assert_eq!(a.pairing.mgmt, Some(true));
    claimed(&mut a, GUEST, HEADSET, Some(HOST_KEY));
    a.input(End::Real, &connection_request(HEADSET));
    assert_eq!(drain(&mut a, End::Host), vec![key_request(HEADSET)]);
    a.input(End::Host, &key_reply(HEADSET, HOST_KEY));
    assert!(a.next_packet(End::Real).is_none());
    let heard = drain(&mut a, End::Host);
    assert_eq!(heard, vec![replied(0x040b, HEADSET)]);
    a.at(10 * PROBE_MS);
    assert!(drain(&mut a, End::Host).is_empty(), "no probe goes again");
}

/// R's Connection Request from a peer whose key the guest holds goes to the guest once H says
/// it holds no key for it, and the guest's accept makes the guest's link.
#[test]
fn an_inbound_from_a_guest_bonded_peer_goes_to_the_guest() {
    let mut a = under_mgmt();
    claimed(&mut a, GUEST, HEADSET, None);
    let request = connection_request(HEADSET);
    a.input(End::Real, &request);
    assert_eq!(drain(&mut a, End::Host), vec![key_request(HEADSET)]);
    assert!(drain(&mut a, End::Guest).is_empty());
    a.input(End::Host, &negative(HEADSET));
    assert_eq!(drain(&mut a, End::Host), vec![replied(0x040c, HEADSET)]);
    assert_eq!(drain(&mut a, End::Guest), vec![request]);
    assert!(a.next_packet(End::Real).is_none());
    let accept = naming(0x0409, HEADSET, &[0x01]);
    a.input(End::Guest, &accept);
    assert_eq!(answer_r(&mut a), vec![accept]);
    let done = connection_complete(0, 0x0041, HEADSET);
    a.input(End::Real, &done);
    assert_eq!(drain(&mut a, End::Guest), vec![status(0x0409, 0), done]);
    assert!(drain(&mut a, End::Host).is_empty());
    assert_eq!(a.owners.given(0x0041), Some(Stack::Guest));
}

/// The guest's claim holds where H's key for the peer is the one it held at the claim; where H
/// holds another, the host paired the peer since: the request goes to the host and the guest's
/// claim ends, so that the peer's next request goes to the host at once, with no probe.
#[test]
fn a_host_key_changed_since_the_guests_pairing_wins() {
    let mut a = under_mgmt();
    claimed(&mut a, GUEST, HEADSET, Some(HOST_KEY));
    claimed(&mut a, GUEST, SPEAKER, Some(HOST_KEY));
    let request = connection_request(HEADSET);
    a.input(End::Real, &request);
    assert_eq!(drain(&mut a, End::Host), vec![key_request(HEADSET)]);
    a.input(End::Host, &key_reply(HEADSET, HOST_KEY));
    assert_eq!(drain(&mut a, End::Host), vec![replied(0x040b, HEADSET)]);
    assert_eq!(drain(&mut a, End::Guest), vec![request]);
    let request = connection_request(SPEAKER);
    a.input(End::Real, &request);
    assert_eq!(drain(&mut a, End::Host), vec![key_request(SPEAKER)]);
    a.input(End::Host, &key_reply(SPEAKER, NEW_HOST_KEY));
    let heard = drain(&mut a, End::Host);
    assert_eq!(heard, vec![replied(0x040b, SPEAKER), request.clone()]);
    assert!(drain(&mut a, End::Guest).is_empty());
    assert!(a.records().claim(HEADSET).is_some());
    assert!(a.records().claim(SPEAKER).is_none());
    let reject = naming(0x040a, SPEAKER, &[0x0f]);
    a.input(End::Host, &reject);
    assert_eq!(answer_r(&mut a), vec![reject]);
    let rejected = connection_complete(0x0f, 0, SPEAKER);
    a.input(End::Real, &rejected);
    assert_eq!(drain(&mut a, End::Host), vec![status(0x040a, 0), rejected]);
    a.input(End::Real, &request);
    assert_eq!(drain(&mut a, End::Host), vec![request]);
}

/// Where H, under mgmt, answers neither probe for a peer whose key the guest holds, the arbiter
/// rejects R's request with Limited Resources, counted: R's Connection Complete for the reject
/// goes to no stack, and a create toward the peer meanwhile is answered ACL Connection Already
/// Exists, as R would. The peer's retry is decided again: H answers now, and it goes to the
/// guest.
#[test]
fn a_probe_timeout_on_an_inbound_guest_peer_rejects_it_this_time() {
    let mut a = under_mgmt();
    claimed(&mut a, GUEST, HEADSET, None);
    let request = connection_request(HEADSET);
    a.input(End::Real, &request);
    assert_eq!(drain(&mut a, End::Host), vec![key_request(HEADSET)]);
    assert_eq!(a.deadline(), Some(PROBE_MS));
    a.at(PROBE_MS - 1);
    assert!(drain(&mut a, End::Host).is_empty());
    a.at(PROBE_MS);
    assert_eq!(drain(&mut a, End::Host), vec![key_request(HEADSET)]);
    assert!(a.next_packet(End::Real).is_none());
    a.at(2 * PROBE_MS);
    let reject = naming(0x040a, HEADSET, &[0x0d]);
    assert_eq!(answer_r(&mut a), vec![reject]);
    assert_eq!(a.count(UNANSWERED), 1);
    let mut create = HEADSET.to_vec();
    create.extend_from_slice(&[0x18, 0xcc, 0x01, 0x00, 0x00, 0x00, 0x01]);
    a.input(End::Guest, &command(0x0405, &create));
    let exists = status(0x0405, hci::ACL_EXISTS);
    assert_eq!(drain(&mut a, End::Guest), vec![exists]);
    a.input(End::Real, &connection_complete(0x0d, 0, HEADSET));
    assert!(drain(&mut a, End::Host).is_empty());
    assert!(drain(&mut a, End::Guest).is_empty());
    a.input(End::Real, &request);
    assert_eq!(drain(&mut a, End::Host), vec![key_request(HEADSET)]);
    a.input(End::Host, &negative(HEADSET));
    assert_eq!(drain(&mut a, End::Host), vec![replied(0x040c, HEADSET)]);
    assert_eq!(drain(&mut a, End::Guest), vec![request]);
}

/// A probe H does not answer, where H answered no liveness probe either, says H holds no key:
/// a kernel without mgmt answers none, and holds none. So the request from a peer whose key the
/// guest holds goes to the guest once both probes end unanswered, and nothing is rejected.
#[test]
fn a_probe_with_no_answer_counts_as_no_host_key() {
    let mut a = raw();
    claimed(&mut a, GUEST, HEADSET, None);
    host_reset(&mut a);
    let request = connection_request(HEADSET);
    a.input(End::Real, &request);
    assert_eq!(drain(&mut a, End::Host), vec![key_request(HEADSET)]);
    a.at(PROBE_MS);
    let heard = drain(&mut a, End::Host);
    assert_eq!(heard, vec![key_request(NOWHERE), key_request(HEADSET)]);
    assert!(drain(&mut a, End::Guest).is_empty());
    a.at(2 * PROBE_MS);
    assert_eq!(drain(&mut a, End::Guest), vec![request]);
    assert!(drain(&mut a, End::Host).is_empty());
    assert_eq!(a.pairing.mgmt, Some(false));
    assert_eq!(a.count(UNANSWERED), 0);
}

/// Where H answers no liveness probe, it is not under mgmt and holds no key: no probe goes to it
/// after, a guest pairing and a request from a peer whose key the guest holds go to the guest at
/// once, and nothing is refused.
#[test]
fn a_host_without_mgmt_never_refuses() {
    let mut a = raw();
    claimed(&mut a, GUEST, SPEAKER, None);
    host_reset(&mut a);
    a.at(PROBE_MS);
    assert_eq!(drain(&mut a, End::Host), vec![key_request(NOWHERE)]);
    a.at(2 * PROBE_MS);
    assert_eq!(a.pairing.mgmt, Some(false));
    guest_link(&mut a, HEADSET, 0x0041);
    let request = key_request(HEADSET);
    a.input(End::Real, &request);
    assert_eq!(drain(&mut a, End::Guest), vec![request]);
    let inbound = connection_request(SPEAKER);
    a.input(End::Real, &inbound);
    assert_eq!(drain(&mut a, End::Guest), vec![inbound]);
    assert!(drain(&mut a, End::Host).is_empty());
    assert_eq!(a.count(PAIRING_REFUSED), 0);
}

/// R's Connection Request from a peer whose key no guest holds goes to the host at once, with
/// no probe, where the guest is not discoverable: to the host, as before.
#[test]
fn an_inbound_from_an_unknown_peer_goes_to_the_host_when_neither_is_discoverable() {
    let mut a = under_mgmt();
    let request = connection_request(KEYBOARD);
    a.input(End::Real, &request);
    assert_eq!(drain(&mut a, End::Host), vec![request]);
    assert!(drain(&mut a, End::Guest).is_empty());
}

/// R's Connection Request from a peer whose key a guest that is not here holds is rejected,
/// counted, the peer then seeing a computer that is away: here another VM's guest holds it,
/// and then, with no guest named, the guest's own claim.
#[test]
fn an_inbound_for_a_gone_guests_peer_is_rejected() {
    let reject = naming(0x040a, HEADSET, &[0x0d]);
    let mut a = under_mgmt();
    claimed(&mut a, OTHER, HEADSET, None);
    a.input(End::Real, &connection_request(HEADSET));
    a.input(End::Host, &negative(HEADSET));
    assert_eq!(answer_r(&mut a), vec![reject.clone()]);
    let heard = drain(&mut a, End::Host);
    assert_eq!(heard, vec![key_request(HEADSET), replied(0x040c, HEADSET)]);
    assert!(drain(&mut a, End::Guest).is_empty());
    assert_eq!(a.count(GUEST_AWAY), 1);
    let mut a = raw_with(Config::default());
    claimed(&mut a, GUEST, HEADSET, None);
    a.input(End::Real, &connection_request(HEADSET));
    assert_eq!(answer_r(&mut a), vec![reject]);
    assert!(drain(&mut a, End::Host).is_empty());
    assert!(drain(&mut a, End::Guest).is_empty());
    assert_eq!(a.count(GUEST_AWAY), 1);
}

/// Once the runner says a guest went for good (its VM deleted), its claims end: its peer's
/// request, rejected while the claim held, then goes to the host at once, and the records
/// changed, for the runner to save.
#[test]
fn a_forgotten_identitys_peers_are_no_longer_rejected() {
    let mut a = under_mgmt();
    claimed(&mut a, OTHER, HEADSET, None);
    let request = connection_request(HEADSET);
    a.input(End::Real, &request);
    a.input(End::Host, &negative(HEADSET));
    assert_eq!(answer_r(&mut a), vec![naming(0x040a, HEADSET, &[0x0d])]);
    a.input(End::Real, &connection_complete(0x0d, 0, HEADSET));
    drain(&mut a, End::Host);
    assert!(a.records_to_save().is_some());
    assert!(a.records_to_save().is_none());
    a.forget_guest(OTHER);
    assert!(a.records().claim(HEADSET).is_none());
    assert!(a.records_to_save().is_some(), "the records changed");
    a.input(End::Real, &request);
    assert_eq!(drain(&mut a, End::Host), vec![request]);
}

/// The guest's Link Key Notification records its claim on the peer's key, with H's key for the
/// peer its probe saw; so does the guest's own Link Key Request Reply that an Authentication
/// Complete of success follows, and not before it. The records then changed, for the runner to
/// save, and the peer's request goes to the guest.
#[test]
fn the_guests_link_key_notification_records_the_peer() {
    let mut a = under_mgmt();
    guest_link(&mut a, HEADSET, 0x0041);
    guest_link(&mut a, SPEAKER, 0x0042);
    assert!(a.records_to_save().is_none());
    let request = key_request(HEADSET);
    a.input(End::Real, &request);
    assert_eq!(drain(&mut a, End::Host), vec![key_request(HEADSET)]);
    a.input(End::Host, &negative(HEADSET));
    drain(&mut a, End::Host);
    assert_eq!(drain(&mut a, End::Guest), vec![request]);
    a.input(End::Guest, &negative(HEADSET));
    assert_eq!(answer_r(&mut a), vec![negative(HEADSET)]);
    drain(&mut a, End::Guest);
    let notified = key_notification(HEADSET, GUEST_KEY);
    a.input(End::Real, &notified);
    assert_eq!(drain(&mut a, End::Guest), vec![notified]);
    let (id, claim) = a.records().claim(HEADSET).unwrap();
    assert_eq!(id, a.records().hash(&GUEST));
    assert_eq!(claim.host_key, None);
    assert!(a.records_to_save().is_some());
    a.input(End::Real, &key_request(SPEAKER));
    a.input(End::Host, &key_reply(SPEAKER, HOST_KEY));
    drain(&mut a, End::Host);
    drain(&mut a, End::Guest);
    a.input(End::Guest, &key_reply(SPEAKER, GUEST_KEY));
    assert_eq!(answer_r(&mut a), vec![key_reply(SPEAKER, GUEST_KEY)]);
    assert!(a.records().claim(SPEAKER).is_none(), "it waits for success");
    let success = event(hci::AUTHENTICATION_COMPLETE, &[0, 0x42, 0x00]);
    a.input(End::Real, &success);
    let (_, claim) = a.records().claim(SPEAKER).unwrap();
    assert_eq!(claim.host_key, Some(a.records().hash(&HOST_KEY)));
    a.input(End::Real, &disconnected(0x0041));
    drain(&mut a, End::Guest);
    let inbound = connection_request(HEADSET);
    a.input(End::Real, &inbound);
    a.input(End::Host, &negative(HEADSET));
    assert_eq!(drain(&mut a, End::Guest), vec![inbound]);
}

/// The guest's Negative Reply for a peer says it forgot the peer: its claim ends, and the
/// peer's next request goes to the host at once.
#[test]
fn the_guests_negative_reply_drops_it() {
    let mut a = under_mgmt();
    claimed(&mut a, GUEST, HEADSET, None);
    guest_link(&mut a, HEADSET, 0x0041);
    a.input(End::Real, &key_request(HEADSET));
    a.input(End::Host, &negative(HEADSET));
    drain(&mut a, End::Host);
    assert_eq!(drain(&mut a, End::Guest), vec![key_request(HEADSET)]);
    a.input(End::Guest, &negative(HEADSET));
    assert_eq!(answer_r(&mut a), vec![negative(HEADSET)]);
    assert!(a.records().claim(HEADSET).is_none());
    a.input(End::Real, &disconnected(0x0041));
    let request = connection_request(HEADSET);
    a.input(End::Real, &request);
    assert_eq!(drain(&mut a, End::Host), vec![request]);
}

/// Where H, under mgmt, answers neither probe for the peer of a guest's pairing, the pairing is
/// refused, counted: the arbiter answers R's Link Key Request with the Negative Reply, then R's
/// IO Capability Request with its Negative Reply, reason Pairing Not Allowed, or R's PIN Code
/// Request with its Negative Reply. The guest hears none of it but R's failed pairing, and its
/// next try probes again.
#[test]
fn a_probe_timeout_refuses_a_new_guest_pairing_with_pairing_not_allowed() {
    let mut a = under_mgmt();
    guest_link(&mut a, HEADSET, 0x0041);
    let io = naming(0x0434, HEADSET, &[0x18]);
    let pin = naming(0x040e, HEADSET, &[]);
    let cases = [
        (1, hci::IO_CAPABILITY_REQUEST, io),
        (2, hci::PIN_CODE_REQUEST, pin),
    ];
    for (n, code, refusal) in cases {
        let start = (n - 1) * 2 * PROBE_MS;
        a.input(End::Real, &key_request(HEADSET));
        assert_eq!(drain(&mut a, End::Host), vec![key_request(HEADSET)]);
        assert!(drain(&mut a, End::Guest).is_empty());
        a.at(start + PROBE_MS);
        assert_eq!(drain(&mut a, End::Host), vec![key_request(HEADSET)]);
        a.at(start + 2 * PROBE_MS);
        assert_eq!(answer_r(&mut a), vec![negative(HEADSET)]);
        a.input(End::Real, &about(code, HEADSET, &[]));
        assert_eq!(answer_r(&mut a), vec![refusal]);
        assert!(drain(&mut a, End::Guest).is_empty());
        assert!(drain(&mut a, End::Host).is_empty());
        let failed = event(hci::AUTHENTICATION_COMPLETE, &[0x18, 0x41, 0x00]);
        a.input(End::Real, &failed);
        assert_eq!(drain(&mut a, End::Guest), vec![failed]);
        assert_eq!(a.count(PAIRING_REFUSED), n);
    }
}

/// With H down, a guest pairing is refused only with a peer H was seen to hold a key for, and
/// the others pair as ever. A request from a peer whose key the guest holds is rejected only
/// where H was seen to hold another key since the claim; a probe for one when H goes down ends
/// at once.
#[test]
fn with_h_down_only_known_host_peers_are_refused() {
    let mut a = under_mgmt();
    let mut records = a.records().clone();
    let key = records.hash(&HOST_KEY);
    records.host_keyed(HEADSET, key, false);
    records.host_keyed(PHONE, key, false);
    a.load_records(records);
    claimed(&mut a, GUEST, KEYBOARD, None);
    claimed(&mut a, GUEST, PHONE, None);
    guest_link(&mut a, HEADSET, 0x0041);
    guest_link(&mut a, SPEAKER, 0x0042);
    let inbound = connection_request(KEYBOARD);
    a.input(End::Real, &inbound);
    assert_eq!(drain(&mut a, End::Host), vec![key_request(KEYBOARD)]);
    a.host_down();
    assert_eq!(drain(&mut a, End::Guest), vec![inbound]);
    a.input(End::Real, &connection_request(PHONE));
    assert_eq!(answer_r(&mut a), vec![naming(0x040a, PHONE, &[0x0d])]);
    a.input(End::Real, &key_request(HEADSET));
    assert_eq!(answer_r(&mut a), vec![negative(HEADSET)]);
    a.input(End::Real, &key_request(SPEAKER));
    assert_eq!(drain(&mut a, End::Guest), vec![key_request(SPEAKER)]);
    assert!(drain(&mut a, End::Host).is_empty());
    assert_eq!(a.count(PAIRING_REFUSED), 1);
    assert_eq!(a.count(UNANSWERED), 1);
}

/// A peer both sides paired goes to the side that paired it last: the guest's pairing after the
/// host's, made where H held its key, keeps the peer's requests for the guest while H holds that
/// key; the host's pairing after it ends the guest's claim, and they go to the host.
#[test]
fn a_peer_bonded_to_both_goes_to_the_latest_pairing() {
    let mut a = under_mgmt();
    host_link(&mut a, HEADSET, 0x0040);
    a.input(End::Real, &key_notification(HEADSET, HOST_KEY));
    a.input(End::Real, &disconnected(0x0040));
    assert_eq!(drain(&mut a, End::Host).len(), 2);
    guest_link(&mut a, HEADSET, 0x0041);
    a.input(End::Real, &key_request(HEADSET));
    a.input(End::Host, &key_reply(HEADSET, HOST_KEY));
    drain(&mut a, End::Host);
    assert_eq!(drain(&mut a, End::Guest), vec![key_request(HEADSET)]);
    a.input(End::Guest, &negative(HEADSET));
    answer_r(&mut a);
    a.input(End::Real, &key_notification(HEADSET, GUEST_KEY));
    a.input(End::Real, &disconnected(0x0041));
    drain(&mut a, End::Guest);
    let request = connection_request(HEADSET);
    a.input(End::Real, &request);
    a.input(End::Host, &key_reply(HEADSET, HOST_KEY));
    drain(&mut a, End::Host);
    assert_eq!(drain(&mut a, End::Guest), vec![request.clone()]);
    let reject = naming(0x040a, HEADSET, &[0x0f]);
    a.input(End::Guest, &reject);
    answer_r(&mut a);
    a.input(End::Real, &connection_complete(0x0f, 0, HEADSET));
    drain(&mut a, End::Guest);
    host_link(&mut a, HEADSET, 0x0040);
    a.input(End::Real, &key_notification(HEADSET, NEW_HOST_KEY));
    a.input(End::Real, &disconnected(0x0040));
    drain(&mut a, End::Host);
    assert!(a.records().claim(HEADSET).is_none());
    a.input(End::Real, &request);
    assert_eq!(drain(&mut a, End::Host), vec![request]);
}

/// The probes running at once are bounded: a request from a peer whose key the guest holds,
/// past them, is taken as H not answering, counted, and rejected this time.
#[test]
fn a_probe_past_the_probes_kept_is_taken_as_unanswered() {
    let mut a = under_mgmt();
    let mut last = [0u8; 6];
    for i in 0..=MAX_PROBES {
        last = [0x40, 0x41, 0x42, 0x43, 0x44, u8::try_from(i).unwrap()];
        claimed(&mut a, GUEST, last, None);
        a.input(End::Real, &connection_request(last));
    }
    assert_eq!(drain(&mut a, End::Host).len(), MAX_PROBES);
    assert_eq!(a.count(PROBES_FULL), 1);
    assert_eq!(answer_r(&mut a), vec![naming(0x040a, last, &[0x0d])]);
    assert_eq!(a.count(UNANSWERED), 1);
}

/// R's Connection Request from a peer whose key no stack holds goes to the discoverable stack:
/// to the guest, once H says it holds no key, where the guest wants inquiry scan; to the host,
/// with no probe, once the host turned inquiry scan on after the guest.
#[test]
fn an_inbound_from_an_unknown_peer_goes_to_the_discoverable_stack() {
    let mut a = under_mgmt();
    guest_discoverable(&mut a);
    let request = connection_request(KEYBOARD);
    a.input(End::Real, &request);
    assert_eq!(drain(&mut a, End::Host), vec![key_request(KEYBOARD)]);
    a.input(End::Host, &negative(KEYBOARD));
    assert_eq!(drain(&mut a, End::Host), vec![replied(0x040c, KEYBOARD)]);
    assert_eq!(drain(&mut a, End::Guest), vec![request]);
    a.input(End::Host, &command(0x0c1a, &[0x03]));
    answer_r(&mut a);
    drain(&mut a, End::Host);
    drain(&mut a, End::Guest);
    let request = connection_request(PHONE);
    a.input(End::Real, &request);
    assert_eq!(drain(&mut a, End::Host), vec![request]);
    assert!(drain(&mut a, End::Guest).is_empty());
}

/// R's Connection Request decided for the guest is rejected where the guest wants no page
/// scan, counted, and the guest hears nothing of it.
#[test]
fn a_guest_that_wants_no_page_scan_is_offered_no_connection() {
    let mut a = under_mgmt();
    a.input(End::Guest, &command(0x0c1a, &[0x00]));
    answer_r(&mut a);
    drain(&mut a, End::Guest);
    claimed(&mut a, GUEST, HEADSET, None);
    a.input(End::Real, &connection_request(HEADSET));
    a.input(End::Host, &negative(HEADSET));
    assert_eq!(answer_r(&mut a), vec![naming(0x040a, HEADSET, &[0x0d])]);
    assert!(drain(&mut a, End::Guest).is_empty());
    assert_eq!(a.count(super::NOT_CONNECTABLE), 1);
}

/// Where H, under mgmt, answers neither probe for a peer whose key no guest holds, R's request
/// goes to the host, as where H holds a key, though the guest is discoverable: nothing is
/// rejected.
#[test]
fn a_probe_timeout_on_an_unclaimed_inbound_peer_goes_to_the_host() {
    let mut a = under_mgmt();
    guest_discoverable(&mut a);
    let request = connection_request(KEYBOARD);
    a.input(End::Real, &request);
    assert_eq!(drain(&mut a, End::Host), vec![key_request(KEYBOARD)]);
    a.at(PROBE_MS);
    assert_eq!(drain(&mut a, End::Host), vec![key_request(KEYBOARD)]);
    a.at(2 * PROBE_MS);
    assert_eq!(drain(&mut a, End::Host), vec![request]);
    assert!(drain(&mut a, End::Guest).is_empty());
    assert!(a.next_packet(End::Real).is_none());
    assert_eq!(a.count(UNANSWERED), 0);
}

/// R's Connection Request from a peer H holds a key for, by its kernel's answer to the probe,
/// goes to the host though the guest is discoverable, and the host's key is kept.
#[test]
fn an_inbound_from_a_host_bonded_peer_goes_to_the_host_by_the_kernels_answer() {
    let mut a = under_mgmt();
    guest_discoverable(&mut a);
    let request = connection_request(SPEAKER);
    a.input(End::Real, &request);
    assert_eq!(drain(&mut a, End::Host), vec![key_request(SPEAKER)]);
    a.input(End::Host, &key_reply(SPEAKER, HOST_KEY));
    let heard = drain(&mut a, End::Host);
    assert_eq!(heard, vec![replied(0x040b, SPEAKER), request]);
    assert!(drain(&mut a, End::Guest).is_empty());
    let held = a.records().hash(&HOST_KEY);
    assert_eq!(a.records().host_key(SPEAKER), Some(held));
}
