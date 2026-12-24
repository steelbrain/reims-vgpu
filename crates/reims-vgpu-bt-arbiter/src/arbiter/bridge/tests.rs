use super::{CHANGE_REFUSED, RANDOM_BYTES, RANDOM_SHORT, SMP_ANSWERED, SMP_UNANSWERED};
use crate::arbiter::pairing::{PAIRING_REFUSED, PROBE_MS};
use crate::arbiter::{Arbiter, Config, End, Stack};
use crate::hci;
use crate::records::{LinkKey, Records};
use crate::rig::{
    Rig, about, answer_r, claimed, command, connection_complete, connection_request,
    create_connection, disconnected, event, key_reply, key_request, naming, negative, r_answered,
    replied, status,
};
#[cfg(unix)]
use crate::runner::feed_random;
use crate::virt::Caps;
use reims_vgpu_wireless::bluetooth::sharing;

/// The guest's identity: a static random address.
const GUEST: [u8; 6] = [0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0xcf];
/// Peers over BR/EDR.
const HEADSET: [u8; 6] = [0x11, 0x12, 0x13, 0x14, 0x15, 0x16];
const SPEAKER: [u8; 6] = [0x21, 0x22, 0x23, 0x24, 0x25, 0x26];
/// The liveness probe's address.
const NOWHERE: [u8; 6] = [0; 6];
/// The runner's random bytes for the records' hash.
const SEED: [u8; 16] = [
    0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe, 0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef,
];
/// The runner's random bytes for the first stand-in.
const STAND_IN: [u8; 16] = [
    0xc3, 0x1f, 0x88, 0x02, 0x4d, 0x9e, 0x61, 0xb7, 0x35, 0xea, 0x0c, 0x73, 0xd4, 0x29, 0x96, 0x5b,
];
/// Link keys: the host's, its next, one it made where the arbiter did not see it, the peer's
/// own new one, and the guest's own.
const HOST_KEY: [u8; 16] = [0x5a; 16];
const NEW_HOST_KEY: [u8; 16] = [0x6b; 16];
const OUTSIDE_KEY: [u8; 16] = [0x4d; 16];
const PEER_KEY: [u8; 16] = [0x2e; 16];
const GUEST_KEY: [u8; 16] = [0x7c; 16];
/// SMP's Pairing Request: IO capability, OOB flag, auth requirements, key size, the keys each
/// side distributes.
const PAIRING_REQUEST: [u8; 7] = [0x01, 0x03, 0x00, 0x01, 0x10, 0x07, 0x07];
/// SMP's Pairing Failed, Pairing Not Supported.
const PAIRING_FAILED: [u8; 2] = [0x05, 0x05];
/// The count kind of the guest's packets past its share of R's buffers.
const PAST_SHARE: &str = "ACL data from G past its share of R's buffers, dropped";

/// The arbiter with the guest's identity, its init of R ended, its records new from [`SEED`],
/// [`STAND_IN`]'s random bytes given, and the guest's page scan on.
fn raw() -> Arbiter {
    let config = Config {
        guest_address: Some(GUEST),
        ..Config::default()
    };
    let mut rig = Rig::with(config, Caps::default());
    rig.settle();
    assert!(rig.a.ready());
    let mut a = rig.a;
    a.load_records(Records::new(SEED));
    a.give_random(&STAND_IN);
    a.input(End::Guest, &command(0x0c1a, &[0x02]));
    answer_r(&mut a);
    drain(&mut a, End::Guest);
    drain(&mut a, End::Host);
    a
}

/// [`raw`] where H reset and answered the liveness probe: it is under mgmt.
fn under_mgmt() -> Arbiter {
    let mut a = raw();
    a.input(End::Host, &command(hci::RESET, &[]));
    answer_r(&mut a);
    let heard = drain(&mut a, End::Host);
    assert_eq!(heard.last(), Some(&key_request(NOWHERE)));
    a.input(End::Host, &negative(NOWHERE));
    assert_eq!(drain(&mut a, End::Host), vec![replied(0x040c, NOWHERE)]);
    a
}

thread_local! {
    /// Every packet the guest heard through [`drain`] in this test's thread.
    static HEARD: std::cell::RefCell<Vec<Vec<u8>>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Every packet waiting for `end`; the guest's are also kept, for [`guest_heard`].
fn drain(a: &mut Arbiter, end: End) -> Vec<Vec<u8>> {
    let packets: Vec<Vec<u8>> = std::iter::from_fn(|| a.next_packet(end)).collect();
    if end == End::Guest {
        HEARD.with_borrow_mut(|h| h.extend(packets.iter().cloned()));
    }
    packets
}

/// Every packet the guest heard through [`drain`] in this test's thread.
fn guest_heard() -> Vec<Vec<u8>> {
    HEARD.with_borrow(Vec::clone)
}

/// The H4 bytes of R's Authentication Complete with `status` for `handle`.
fn authentication_complete(status: u8, handle: u16) -> Vec<u8> {
    let [lo, hi] = handle.to_le_bytes();
    event(hci::AUTHENTICATION_COMPLETE, &[status, lo, hi])
}

/// The H4 bytes of an ACL packet on `handle`, a first automatically flushable fragment, of
/// `payload` on L2CAP's channel `cid`.
fn acl(handle: u16, cid: u16, payload: &[u8]) -> Vec<u8> {
    let len = u16::try_from(payload.len()).unwrap();
    let mut p = vec![hci::ACL];
    p.extend_from_slice(&(handle | 0x2000).to_le_bytes());
    p.extend_from_slice(&(len + 4).to_le_bytes());
    p.extend_from_slice(&len.to_le_bytes());
    p.extend_from_slice(&cid.to_le_bytes());
    p.extend_from_slice(payload);
    p
}

/// The H4 bytes of a Number Of Completed Packets of `n` for `handle`.
fn completed(handle: u16, n: u16) -> Vec<u8> {
    let [lo, hi] = handle.to_le_bytes();
    let [a, b] = n.to_le_bytes();
    event(hci::NUMBER_OF_COMPLETED_PACKETS, &[1, lo, hi, a, b])
}

/// The H4 bytes of a Link Key Notification of `key` for `peer`, of `key_type`.
fn key_notification(peer: [u8; 6], key: [u8; 16], key_type: u8) -> Vec<u8> {
    let mut p = key.to_vec();
    p.push(key_type);
    about(hci::LINK_KEY_NOTIFICATION, peer, &p)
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

/// R's link on `handle` ends, every stack's hearing of it taken.
fn link_ends(a: &mut Arbiter, handle: u16) {
    a.input(End::Real, &disconnected(handle));
    drain(a, End::Guest);
    drain(a, End::Host);
}

/// The guest asks R to authenticate its link on `handle`.
fn authenticate(a: &mut Arbiter, handle: u16) {
    let asked = command(0x0411, &handle.to_le_bytes());
    a.input(End::Guest, &asked);
    assert_eq!(answer_r(a), vec![asked]);
    assert_eq!(drain(a, End::Guest), vec![r_answered(0x0411)]);
}

/// R asks for `peer`'s key on the guest's link, H answering the probe with `host`, its key or
/// none: the guest then hears R's request.
fn key_asked(a: &mut Arbiter, peer: [u8; 6], host: Option<[u8; 16]>) {
    a.input(End::Real, &key_request(peer));
    assert_eq!(drain(a, End::Host), vec![key_request(peer)]);
    let (answer, op) = match host {
        Some(key) => (key_reply(peer, key), 0x040b),
        None => (negative(peer), 0x040c),
    };
    a.input(End::Host, &answer);
    assert_eq!(drain(a, End::Host), vec![replied(op, peer)]);
    assert_eq!(drain(a, End::Guest), vec![key_request(peer)]);
}

/// The guest's create makes its link to `peer` on `handle`, which it authenticates holding no
/// key, H holding [`HOST_KEY`]: the bridge is made. What the guest hears at the
/// authentication's success.
fn bridged(a: &mut Arbiter, peer: [u8; 6], handle: u16) -> Vec<Vec<u8>> {
    guest_link(a, peer, handle);
    authenticate(a, handle);
    key_asked(a, peer, Some(HOST_KEY));
    a.input(End::Guest, &negative(peer));
    assert_eq!(answer_r(a), vec![key_reply(peer, HOST_KEY)]);
    drain(a, End::Guest);
    a.input(End::Real, &authentication_complete(0, handle));
    drain(a, End::Guest)
}

/// The guest authenticates its link to `peer` on `handle` with the stand-in, H answering the
/// probe with `host`: what R is given in the stand-in's place.
fn stand_in_used(a: &mut Arbiter, peer: [u8; 6], handle: u16, host: Option<[u8; 16]>) -> Vec<u8> {
    guest_link(a, peer, handle);
    authenticate(a, handle);
    key_asked(a, peer, host);
    a.input(End::Guest, &key_reply(peer, STAND_IN));
    let sent = answer_r(a);
    assert_eq!(drain(a, End::Guest), vec![r_answered(0x040b)]);
    let done = authentication_complete(0, handle);
    a.input(End::Real, &done);
    assert_eq!(drain(a, End::Guest), vec![done], "no new notification");
    assert_eq!(sent.len(), 1);
    sent.into_iter().next().unwrap()
}

/// The guest's create makes its link to `peer` on `handle`, and its own pairing with the peer,
/// H holding no key for it, makes [`GUEST_KEY`] of `key_type`; the link then ends.
fn guest_pairs(a: &mut Arbiter, peer: [u8; 6], handle: u16, key_type: u8) {
    guest_link(a, peer, handle);
    authenticate(a, handle);
    key_asked(a, peer, None);
    a.input(End::Guest, &negative(peer));
    assert_eq!(answer_r(a), vec![negative(peer)]);
    drain(a, End::Guest);
    let own = key_notification(peer, GUEST_KEY, key_type);
    a.input(End::Real, &own);
    assert_eq!(drain(a, End::Guest), vec![own]);
    let done = authentication_complete(0, handle);
    a.input(End::Real, &done);
    assert_eq!(drain(a, End::Guest), vec![done]);
    link_ends(a, handle);
}

/// The guest holds `peer`'s key, [`GUEST_KEY`] of `key_type`, H holding `host_key` at its
/// claim.
fn guest_keyed(a: &mut Arbiter, peer: [u8; 6], host_key: Option<[u8; 16]>, key_type: u8) {
    let mut records = a.records().clone();
    let key = host_key.map(|k| records.hash(&k));
    records.guest_paired(GUEST, peer, key);
    records.guest_key(GUEST, peer, LinkKey(GUEST_KEY), Some(key_type));
    a.load_records(records);
}

/// R makes the host's link to `peer` on `handle` and asks for the peer's key on it: H hears
/// the request.
fn host_asked(a: &mut Arbiter, peer: [u8; 6], handle: u16) {
    host_link(a, peer, handle);
    a.input(End::Real, &key_request(peer));
    assert_eq!(drain(a, End::Host), vec![key_request(peer)]);
}

/// The host's own create makes its link to `peer` on `handle`, and R asks for the peer's key on
/// it: H hears the request.
fn host_connects(a: &mut Arbiter, peer: [u8; 6], handle: u16) {
    let create = command(0x0405, &create_connection(peer));
    a.input(End::Host, &create);
    assert_eq!(answer_r(a), vec![create]);
    drain(a, End::Host);
    host_asked(a, peer, handle);
}

/// H holds `key` for `peer`, whose link on `handle` R asked H for the key of: H's reply goes to
/// R as it is, and the peer refuses it, which H hears, the arbiter asking for nothing more.
fn hosts_key_refused(a: &mut Arbiter, peer: [u8; 6], handle: u16, key: [u8; 16]) {
    a.input(End::Host, &key_reply(peer, key));
    assert_eq!(answer_r(a), vec![key_reply(peer, key)], "H's own");
    assert_eq!(drain(a, End::Host), vec![r_answered(0x040b)]);
    let refused = authentication_complete(0x05, handle);
    a.input(End::Real, &refused);
    assert_eq!(drain(a, End::Host), vec![refused]);
    assert!(a.next_packet(End::Real).is_none(), "nothing goes again");
}

/// The guest's VM stops: its view resets, and no guest is attached. As in the service, no
/// address is configured for one: a guest is the one its model names.
fn vm_off(a: &mut Arbiter) {
    a.config.guest_address = None;
    a.detach_guest();
    answer_r(a);
    assert!(a.guest_may_attach());
}

/// The VM starts again, its model naming the same identity, and its guest turns page scan on:
/// it hears nothing but its own command's answer.
fn vm_on(a: &mut Arbiter) {
    a.attach_guest();
    a.input(End::Guest, &sharing::hello(GUEST, false));
    a.input(End::Guest, &command(0x0c1a, &[0x02]));
    answer_r(a);
    assert_eq!(drain(a, End::Guest), vec![r_answered(0x0c1a)]);
}

/// Only the guest's own create makes the bridge: on a link it accepted, its Negative Reply
/// goes to R though H holds a key for the peer, and R's requests on the host's links go to H
/// alone.
#[test]
fn b1_fires_only_on_the_guests_own_connect() {
    let mut a = under_mgmt();
    claimed(&mut a, GUEST, HEADSET, Some(HOST_KEY));
    let request = connection_request(HEADSET);
    a.input(End::Real, &request);
    assert_eq!(drain(&mut a, End::Host), vec![key_request(HEADSET)]);
    a.input(End::Host, &key_reply(HEADSET, HOST_KEY));
    drain(&mut a, End::Host);
    assert_eq!(drain(&mut a, End::Guest), vec![request]);
    let accept = naming(0x0409, HEADSET, &[0x01]);
    a.input(End::Guest, &accept);
    assert_eq!(answer_r(&mut a), vec![accept]);
    a.input(End::Real, &connection_complete(0, 0x0043, HEADSET));
    drain(&mut a, End::Guest);
    key_asked(&mut a, HEADSET, Some(HOST_KEY));
    a.input(End::Guest, &negative(HEADSET));
    assert_eq!(answer_r(&mut a), vec![negative(HEADSET)], "the guest's own");
    assert_eq!(drain(&mut a, End::Guest), vec![r_answered(0x040c)]);
    host_link(&mut a, SPEAKER, 0x0044);
    a.input(End::Real, &key_request(SPEAKER));
    assert_eq!(drain(&mut a, End::Host), vec![key_request(SPEAKER)]);
    a.input(End::Host, &key_reply(SPEAKER, HOST_KEY));
    assert_eq!(answer_r(&mut a), vec![key_reply(SPEAKER, HOST_KEY)]);
    assert!(drain(&mut a, End::Guest).is_empty());
    assert_eq!(a.records().shared_peer(HEADSET), None);
    assert_eq!(a.random_wanted(), RANDOM_BYTES - 16, "no stand-in made");
}

/// The guest's own link to a peer the host paired authenticates with the host's key: the
/// guest's Negative Reply is answered by the arbiter, H's key goes to R in its place, and at
/// the authentication's success the guest hears a stand-in's notification ahead of it, never
/// the key.
#[test]
fn a_guest_link_to_a_host_bonded_peer_authenticates_with_the_hosts_key() {
    let mut a = under_mgmt();
    guest_link(&mut a, HEADSET, 0x0042);
    authenticate(&mut a, 0x0042);
    key_asked(&mut a, HEADSET, Some(HOST_KEY));
    a.input(End::Guest, &negative(HEADSET));
    assert_eq!(drain(&mut a, End::Guest), vec![replied(0x040c, HEADSET)]);
    assert_eq!(answer_r(&mut a), vec![key_reply(HEADSET, HOST_KEY)]);
    assert!(drain(&mut a, End::Guest).is_empty(), "R's answer is ours");
    let done = authentication_complete(0, 0x0042);
    a.input(End::Real, &done);
    let given = key_notification(HEADSET, STAND_IN, 0x04);
    assert_eq!(drain(&mut a, End::Guest), vec![given, done]);
    assert!(drain(&mut a, End::Host).is_empty());
    let shared = a.records().shared(GUEST, HEADSET).unwrap();
    assert_eq!(shared.stand_in, Some(LinkKey(STAND_IN)));
    assert_eq!(shared.key, LinkKey(HOST_KEY));
    assert_eq!(shared.last, Stack::Guest);
}

/// The stand-in's notification carries the type of key H's own pairing with the peer showed,
/// and an Unauthenticated Combination Key from P-192 where the arbiter saw none.
#[test]
fn the_stand_ins_notification_carries_the_hosts_key_type() {
    let mut a = under_mgmt();
    host_link(&mut a, HEADSET, 0x0040);
    let paired = key_notification(HEADSET, HOST_KEY, 0x08);
    a.input(End::Real, &paired);
    assert_eq!(drain(&mut a, End::Host), vec![paired]);
    link_ends(&mut a, 0x0040);
    let heard = bridged(&mut a, HEADSET, 0x0041);
    assert_eq!(heard[0], key_notification(HEADSET, STAND_IN, 0x08));
}

/// The guest's reply with its stand-in goes to R with the shared key in its place, and the
/// guest hears R's answer and the authentication's end with no new notification. Where H now
/// holds no key for the peer (the host removed it), or is down, the key kept goes.
#[test]
fn the_stand_in_is_swapped_for_the_real_key_toward_r() {
    let mut a = under_mgmt();
    bridged(&mut a, HEADSET, 0x0042);
    link_ends(&mut a, 0x0042);
    let sent = stand_in_used(&mut a, HEADSET, 0x0043, Some(HOST_KEY));
    assert_eq!(sent, key_reply(HEADSET, HOST_KEY));
    link_ends(&mut a, 0x0043);
    let sent = stand_in_used(&mut a, HEADSET, 0x0044, None);
    assert_eq!(sent, key_reply(HEADSET, HOST_KEY), "the host removed it");
    link_ends(&mut a, 0x0044);
    a.host_down();
    guest_link(&mut a, HEADSET, 0x0045);
    a.input(End::Real, &key_request(HEADSET));
    assert!(drain(&mut a, End::Host).is_empty(), "no probe of H down");
    assert_eq!(drain(&mut a, End::Guest), vec![key_request(HEADSET)]);
    a.input(End::Guest, &key_reply(HEADSET, STAND_IN));
    assert_eq!(answer_r(&mut a), vec![key_reply(HEADSET, HOST_KEY)]);
}

/// H's silence refuses no stand-in: where H, under mgmt, answers no probe, R's request goes to
/// the guest holding one all the same, and the stand-in to R as the key kept. Where the guest
/// answers with the Negative Reply instead, its new pairing is refused.
#[test]
fn a_stand_in_is_never_refused_for_hs_silence() {
    let mut a = under_mgmt();
    bridged(&mut a, HEADSET, 0x0042);
    link_ends(&mut a, 0x0042);
    guest_link(&mut a, HEADSET, 0x0043);
    for start in [0, 2 * PROBE_MS] {
        a.input(End::Real, &key_request(HEADSET));
        assert_eq!(drain(&mut a, End::Host), vec![key_request(HEADSET)]);
        a.at(start + PROBE_MS);
        assert_eq!(drain(&mut a, End::Host), vec![key_request(HEADSET)]);
        a.at(start + 2 * PROBE_MS);
        assert_eq!(drain(&mut a, End::Guest), vec![key_request(HEADSET)]);
        if start == 0 {
            a.input(End::Guest, &key_reply(HEADSET, STAND_IN));
            assert_eq!(answer_r(&mut a), vec![key_reply(HEADSET, HOST_KEY)]);
            drain(&mut a, End::Guest);
        }
    }
    a.input(End::Guest, &negative(HEADSET));
    assert_eq!(answer_r(&mut a), vec![negative(HEADSET)]);
    drain(&mut a, End::Guest);
    a.input(End::Real, &about(hci::IO_CAPABILITY_REQUEST, HEADSET, &[]));
    assert_eq!(answer_r(&mut a), vec![naming(0x0434, HEADSET, &[0x18])]);
    assert!(drain(&mut a, End::Guest).is_empty());
    assert_eq!(a.count(PAIRING_REFUSED), 1);
}

/// Where the host pairs the peer again, the shared key is its new one: from H's Link Key
/// Notification where the arbiter sees that pairing, and else from the probe, whose key is not
/// the one H held when the key was last H's. The guest keeps its stand-in, and hears nothing.
#[test]
fn the_stand_in_follows_the_hosts_new_key() {
    let mut a = under_mgmt();
    bridged(&mut a, HEADSET, 0x0042);
    link_ends(&mut a, 0x0042);
    host_link(&mut a, HEADSET, 0x0043);
    let paired = key_notification(HEADSET, NEW_HOST_KEY, 0x05);
    a.input(End::Real, &paired);
    assert_eq!(drain(&mut a, End::Host), vec![paired]);
    link_ends(&mut a, 0x0043);
    let shared = a.records().shared(GUEST, HEADSET).unwrap();
    assert_eq!((shared.key, shared.key_type), (LinkKey(NEW_HOST_KEY), 0x05));
    let sent = stand_in_used(&mut a, HEADSET, 0x0044, Some(NEW_HOST_KEY));
    assert_eq!(sent, key_reply(HEADSET, NEW_HOST_KEY));
    link_ends(&mut a, 0x0044);
    let sent = stand_in_used(&mut a, HEADSET, 0x0045, Some(OUTSIDE_KEY));
    assert_eq!(sent, key_reply(HEADSET, OUTSIDE_KEY), "paired where unseen");
    let shared = a.records().shared(GUEST, HEADSET).unwrap();
    assert_eq!(shared.key, LinkKey(OUTSIDE_KEY));
    assert_eq!(shared.stand_in, Some(LinkKey(STAND_IN)));
}

/// Where the peer refuses H's key, its Authentication Complete is the arbiter's, which asks R
/// to authenticate the link again; R's next request goes to the guest, whose Negative Reply
/// goes to R this time, and the guest's own pairing runs and makes its claim, with no bridge.
#[test]
fn a_refused_bridge_runs_the_guests_own_pairing_unseen() {
    let mut a = under_mgmt();
    guest_link(&mut a, HEADSET, 0x0042);
    authenticate(&mut a, 0x0042);
    key_asked(&mut a, HEADSET, Some(HOST_KEY));
    a.input(End::Guest, &negative(HEADSET));
    assert_eq!(drain(&mut a, End::Guest), vec![replied(0x040c, HEADSET)]);
    assert_eq!(answer_r(&mut a), vec![key_reply(HEADSET, HOST_KEY)]);
    a.input(End::Real, &authentication_complete(0x06, 0x0042));
    assert!(drain(&mut a, End::Guest).is_empty(), "the refusal is taken");
    assert_eq!(answer_r(&mut a), vec![command(0x0411, &[0x42, 0x00])]);
    assert!(drain(&mut a, End::Guest).is_empty(), "and R's answer");
    key_asked(&mut a, HEADSET, Some(HOST_KEY));
    a.input(End::Guest, &negative(HEADSET));
    assert_eq!(answer_r(&mut a), vec![negative(HEADSET)]);
    assert_eq!(drain(&mut a, End::Guest), vec![r_answered(0x040c)]);
    let io = about(hci::IO_CAPABILITY_REQUEST, HEADSET, &[]);
    a.input(End::Real, &io);
    assert_eq!(drain(&mut a, End::Guest), vec![io]);
    let own = key_notification(HEADSET, GUEST_KEY, 0x04);
    a.input(End::Real, &own);
    assert_eq!(drain(&mut a, End::Guest), vec![own]);
    let done = authentication_complete(0, 0x0042);
    a.input(End::Real, &done);
    assert_eq!(drain(&mut a, End::Guest), vec![done]);
    assert_eq!(a.records().shared_peer(HEADSET), None);
    let (id, _) = a.records().claim(HEADSET).unwrap();
    assert_eq!(id, a.records().hash(&GUEST));
}

/// The guest's Change Connection Link Key on a bridged link is refused with Command Disallowed,
/// counted, and never reaches R; on a link of the guest's own key it goes to R.
#[test]
fn the_guests_change_link_key_on_a_bridged_link_is_refused() {
    let mut a = under_mgmt();
    bridged(&mut a, HEADSET, 0x0042);
    a.input(End::Guest, &command(0x0415, &[0x42, 0x00]));
    let refused = hci::command_status(0x0415, hci::COMMAND_DISALLOWED);
    assert_eq!(drain(&mut a, End::Guest), vec![refused]);
    assert!(a.next_packet(End::Real).is_none());
    assert_eq!(a.count(CHANGE_REFUSED), 1);
    guest_link(&mut a, SPEAKER, 0x0043);
    let change = command(0x0415, &[0x43, 0x00]);
    a.input(End::Guest, &change);
    assert_eq!(answer_r(&mut a), vec![change]);
}

/// The peer's own new key on a bridged link stays in the service: the guest hears nothing,
/// its stand-in now naming the new key, which R is given at the guest's next use of it while H
/// holds the key it held.
#[test]
fn a_peers_new_key_on_a_bridged_link_stays_in_the_service() {
    let mut a = under_mgmt();
    bridged(&mut a, HEADSET, 0x0042);
    a.input(End::Real, &key_notification(HEADSET, PEER_KEY, 0x04));
    assert!(drain(&mut a, End::Guest).is_empty());
    assert!(drain(&mut a, End::Host).is_empty());
    let shared = a.records().shared(GUEST, HEADSET).unwrap();
    assert_eq!(shared.key, LinkKey(PEER_KEY));
    assert_eq!(shared.stand_in, Some(LinkKey(STAND_IN)));
    link_ends(&mut a, 0x0042);
    let sent = stand_in_used(&mut a, HEADSET, 0x0043, Some(HOST_KEY));
    assert_eq!(sent, key_reply(HEADSET, PEER_KEY));
}

/// R's request from a peer whose key is shared goes, with no probe, to the side that last held
/// a link to it: the guest after its bridge, the host after its own link; and to the other
/// side where that one is not here.
#[test]
fn a_bridged_peers_inbound_goes_to_the_side_that_last_held_its_link() {
    let mut a = under_mgmt();
    bridged(&mut a, HEADSET, 0x0042);
    link_ends(&mut a, 0x0042);
    let request = connection_request(HEADSET);
    let timeout = connection_complete(0x10, 0, HEADSET);
    a.input(End::Real, &request);
    assert!(drain(&mut a, End::Host).is_empty(), "no probe");
    assert_eq!(drain(&mut a, End::Guest), vec![request.clone()]);
    a.input(End::Real, &timeout);
    assert_eq!(drain(&mut a, End::Guest), vec![timeout.clone()]);
    host_link(&mut a, HEADSET, 0x0043);
    link_ends(&mut a, 0x0043);
    a.input(End::Real, &request);
    assert_eq!(drain(&mut a, End::Host), vec![request.clone()]);
    assert!(drain(&mut a, End::Guest).is_empty());
    a.input(End::Real, &timeout);
    assert_eq!(drain(&mut a, End::Host), vec![timeout]);
    a.host_down();
    a.input(End::Real, &request);
    assert_eq!(drain(&mut a, End::Guest), vec![request], "H is down");
}

/// The runner tops the random bytes up to what the arbiter wants. A stand-in made of them is
/// never all zeros nor the host's key, a step off one landing on the other taking a second.
#[test]
fn a_stand_in_is_never_zero_nor_the_host_key() {
    let mut a = raw();
    a.bridge.random.clear();
    assert_eq!(a.random_wanted(), RANDOM_BYTES);
    let mut bytes = vec![0; 16];
    bytes.extend_from_slice(&HOST_KEY);
    a.give_random(&bytes);
    assert_eq!(a.random_wanted(), RANDOM_BYTES - 32);
    a.give_random(&[0x11; 2 * RANDOM_BYTES]);
    assert_eq!(a.random_wanted(), 0);
    let mut one = [0; 16];
    one[0] = 1;
    let mut past_key = HOST_KEY;
    past_key[0] = 0x5b;
    assert_eq!(a.stand_in(LinkKey(HOST_KEY)), Some(LinkKey(one)));
    assert_eq!(a.stand_in(LinkKey(HOST_KEY)), Some(LinkKey(past_key)));
    a.bridge.random.clear();
    let mut two = [0; 16];
    two[0] = 2;
    a.give_random(&[0; 16]);
    assert_eq!(a.stand_in(LinkKey(one)), Some(LinkKey(two)));
    let mut wraps = [0; 16];
    wraps[0] = 0xff;
    a.give_random(&wraps);
    assert_eq!(a.stand_in(LinkKey(wraps)), Some(LinkKey(one)));
    assert_eq!(a.stand_in(LinkKey(HOST_KEY)), None);
}

/// With fewer than a stand-in's random bytes, no bridge is made, counted: the guest's Negative
/// Reply goes to R.
#[test]
fn with_too_few_random_bytes_no_bridge_is_made() {
    let mut a = under_mgmt();
    a.bridge.random.clear();
    a.give_random(&[0x33; 15]);
    guest_link(&mut a, HEADSET, 0x0042);
    authenticate(&mut a, 0x0042);
    key_asked(&mut a, HEADSET, Some(HOST_KEY));
    a.input(End::Guest, &negative(HEADSET));
    assert_eq!(answer_r(&mut a), vec![negative(HEADSET)]);
    assert_eq!(a.count(RANDOM_SHORT), 1);
    assert_eq!(a.records().shared_peer(HEADSET), None);
}

/// The runner's feed makes the stand-ins: fed the bytes the arbiter wants, a bridge takes its
/// stand-in from the first 16, and the next feed tops them up. A source that cannot give them
/// all gives none.
#[cfg(unix)]
#[test]
fn the_runners_random_bytes_make_the_stand_in() {
    let mut a = under_mgmt();
    a.bridge.random.clear();
    let fed: Vec<u8> = (0..=255).collect();
    let mut source = fed.as_slice();
    feed_random(&mut a, &mut source).unwrap();
    assert_eq!(a.random_wanted(), 0);
    let heard = bridged(&mut a, HEADSET, 0x0042);
    let first: [u8; 16] = fed[..16].try_into().unwrap();
    assert_eq!(heard[0], key_notification(HEADSET, first, 0x04));
    assert_eq!(a.random_wanted(), 16);
    feed_random(&mut a, &mut source).unwrap();
    assert_eq!(a.random_wanted(), 0);
    a.bridge.random.clear();
    let mut short: &[u8] = &[1; 4];
    assert!(feed_random(&mut a, &mut short).is_err());
    assert_eq!(a.random_wanted(), RANDOM_BYTES);
}

/// SMP over BR/EDR on a bridged link is answered by the arbiter, both ways, with Pairing
/// Failed, Pairing Not Supported, and reaches neither end: the guest's packet is given its
/// room back, and the completion of the answer on R is kept from the guest. A Pairing Failed
/// goes unanswered, and SMP on a link of the guest's own key passes both ways.
#[test]
fn smp_over_br_edr_on_a_bridged_link_is_answered_not_supported() {
    let mut a = under_mgmt();
    bridged(&mut a, HEADSET, 0x0042);
    let request = acl(0x0042, 0x0007, &PAIRING_REQUEST);
    let failed = acl(0x0042, 0x0007, &PAIRING_FAILED);
    a.input(End::Guest, &request);
    assert!(a.next_packet(End::Real).is_none());
    let answer = vec![completed(0x0042, 1), failed.clone()];
    assert_eq!(drain(&mut a, End::Guest), answer);
    a.input(End::Real, &request);
    assert!(drain(&mut a, End::Guest).is_empty());
    assert_eq!(drain(&mut a, End::Real), vec![failed.clone()]);
    a.input(End::Real, &completed(0x0042, 1));
    assert!(drain(&mut a, End::Guest).is_empty(), "the answer's");
    a.input(End::Real, &failed);
    assert!(drain(&mut a, End::Guest).is_empty());
    assert!(a.next_packet(End::Real).is_none(), "no answer to a failure");
    assert_eq!(a.count(SMP_ANSWERED), 3);
    guest_link(&mut a, SPEAKER, 0x0043);
    let own = acl(0x0043, 0x0007, &PAIRING_REQUEST);
    a.input(End::Guest, &own);
    assert_eq!(drain(&mut a, End::Real), vec![own.clone()]);
    a.input(End::Real, &own);
    assert_eq!(drain(&mut a, End::Guest), vec![own]);
}

/// The answer on R takes a packet's room of the guest's share: a packet of the guest's that R
/// then has no room for waits for the answer's completion and goes to R then, and the guest
/// is given back the room of its own packets alone.
#[test]
fn the_guests_data_waits_while_the_bridges_answer_takes_its_room() {
    let mut a = under_mgmt();
    bridged(&mut a, HEADSET, 0x0042);
    let share = a.buffers.shares().guest.acl;
    assert!(share >= 1);
    let data = acl(0x0042, 0x0040, &[1, 2, 3, 4]);
    for _ in 1..share {
        a.input(End::Guest, &data);
    }
    assert_eq!(drain(&mut a, End::Real).len(), usize::from(share - 1));
    a.input(End::Real, &acl(0x0042, 0x0007, &PAIRING_REQUEST));
    let failed = acl(0x0042, 0x0007, &PAIRING_FAILED);
    assert_eq!(drain(&mut a, End::Real), vec![failed]);
    a.input(End::Guest, &data);
    assert!(a.next_packet(End::Real).is_none(), "it waits");
    a.input(End::Real, &completed(0x0042, 1));
    assert!(drain(&mut a, End::Guest).is_empty(), "the answer's");
    assert_eq!(drain(&mut a, End::Real), vec![data]);
    a.input(End::Real, &completed(0x0042, share));
    assert_eq!(drain(&mut a, End::Guest), vec![completed(0x0042, share)]);
    assert_eq!(a.count(PAST_SHARE), 0);
}

/// The answers on R are bounded by the guest's room there: past it, R's SMP goes unanswered,
/// counted. The guest's packets wait for at most as many answers as are on R, one past them
/// refused as one past its share is, and those that waited go to R as the answers complete.
#[test]
fn the_bridges_answers_are_bounded_by_the_guests_room() {
    let mut a = under_mgmt();
    bridged(&mut a, HEADSET, 0x0042);
    let share = a.buffers.shares().guest.acl;
    let request = acl(0x0042, 0x0007, &PAIRING_REQUEST);
    for _ in 0..=share {
        a.input(End::Real, &request);
    }
    assert_eq!(drain(&mut a, End::Real).len(), usize::from(share));
    assert_eq!(a.count(SMP_UNANSWERED), 1);
    let data = acl(0x0042, 0x0040, &[1, 2, 3, 4]);
    for _ in 0..=share {
        a.input(End::Guest, &data);
    }
    assert!(a.next_packet(End::Real).is_none());
    assert_eq!(a.count(PAST_SHARE), 1);
    a.input(End::Real, &completed(0x0042, share));
    assert_eq!(drain(&mut a, End::Real).len(), usize::from(share));
    assert!(drain(&mut a, End::Guest).is_empty());
}

/// A link of the host's own create to a peer whose current key is the guest's own, H holding
/// none, uses the guest's key: H's Negative Reply is answered by the arbiter and R given the guest's key in
/// its place, and at the authentication's success H hears the key's notification ahead of it,
/// of the type the guest's pairing made. The key is shared then, the guest's own key standing
/// in for it, so the guest's next link is bridged.
#[test]
fn a_host_link_to_a_guest_bonded_peer_gets_the_guests_key_and_its_notification() {
    let mut a = under_mgmt();
    guest_pairs(&mut a, HEADSET, 0x0042, 0x05);
    host_connects(&mut a, HEADSET, 0x0043);
    a.input(End::Host, &negative(HEADSET));
    assert_eq!(drain(&mut a, End::Host), vec![replied(0x040c, HEADSET)]);
    assert_eq!(answer_r(&mut a), vec![key_reply(HEADSET, GUEST_KEY)]);
    assert!(drain(&mut a, End::Host).is_empty(), "R's answer is ours");
    let done = authentication_complete(0, 0x0043);
    a.input(End::Real, &done);
    let given = key_notification(HEADSET, GUEST_KEY, 0x05);
    assert_eq!(drain(&mut a, End::Host), vec![given, done]);
    assert!(drain(&mut a, End::Guest).is_empty());
    assert_eq!(a.records().claim(HEADSET), None);
    let shared = a.records().shared(GUEST, HEADSET).unwrap();
    assert_eq!(shared.stand_in, Some(LinkKey(GUEST_KEY)));
    assert_eq!(shared.key, LinkKey(GUEST_KEY));
    assert_eq!(shared.last, Stack::Host);
    let held = a.records().hash(&GUEST_KEY);
    assert_eq!(a.records().host_key(HEADSET), Some(held));
    link_ends(&mut a, 0x0043);
    guest_link(&mut a, HEADSET, 0x0044);
    authenticate(&mut a, 0x0044);
    key_asked(&mut a, HEADSET, Some(GUEST_KEY));
    a.input(End::Guest, &key_reply(HEADSET, GUEST_KEY));
    assert_eq!(answer_r(&mut a), vec![key_reply(HEADSET, GUEST_KEY)]);
    assert!(a.peer_bridged(HEADSET), "its own key stands in");
}

/// A device in range that names itself by the address of one the host paired gets nothing of
/// the host: it refuses the host's key on the guest's link and pairs with the guest, and then
/// on every link to the host, its own or the host's, the host's key goes to R as H gave it,
/// H hears the refusal, and no key's notification reaches H. The host's own device then
/// connects with the host's key.
#[test]
fn a_device_that_takes_a_host_devices_address_gets_nothing_of_the_host() {
    let mut a = under_mgmt();
    guest_link(&mut a, HEADSET, 0x0042);
    authenticate(&mut a, 0x0042);
    key_asked(&mut a, HEADSET, Some(HOST_KEY));
    a.input(End::Guest, &negative(HEADSET));
    assert_eq!(answer_r(&mut a), vec![key_reply(HEADSET, HOST_KEY)]);
    a.input(End::Real, &authentication_complete(0x05, 0x0042));
    assert_eq!(answer_r(&mut a), vec![command(0x0411, &[0x42, 0x00])]);
    drain(&mut a, End::Guest);
    key_asked(&mut a, HEADSET, Some(HOST_KEY));
    a.input(End::Guest, &negative(HEADSET));
    assert_eq!(answer_r(&mut a), vec![negative(HEADSET)]);
    a.input(End::Real, &key_notification(HEADSET, GUEST_KEY, 0x04));
    a.input(End::Real, &authentication_complete(0, 0x0042));
    link_ends(&mut a, 0x0042);
    let (_, claim) = a.records().claim(HEADSET).unwrap();
    assert_eq!(claim.key, Some(LinkKey(GUEST_KEY)));
    let held = a.records().hash(&HOST_KEY);
    host_asked(&mut a, HEADSET, 0x0043);
    hosts_key_refused(&mut a, HEADSET, 0x0043, HOST_KEY);
    link_ends(&mut a, 0x0043);
    host_connects(&mut a, HEADSET, 0x0044);
    hosts_key_refused(&mut a, HEADSET, 0x0044, HOST_KEY);
    link_ends(&mut a, 0x0044);
    assert_eq!(a.records().host_key(HEADSET), Some(held));
    assert_eq!(a.records().shared_peer(HEADSET), None);
    host_asked(&mut a, HEADSET, 0x0045);
    a.input(End::Host, &key_reply(HEADSET, HOST_KEY));
    assert_eq!(answer_r(&mut a), vec![key_reply(HEADSET, HOST_KEY)]);
    drain(&mut a, End::Host);
    let done = authentication_complete(0, 0x0045);
    a.input(End::Real, &done);
    assert_eq!(drain(&mut a, End::Host), vec![done]);
}

/// On a link that came in, H's Negative Reply for a peer of the guest's goes to R as it is:
/// the guest's key is only for a link the host asked for.
#[test]
fn a_link_that_comes_in_to_the_host_gets_no_key_of_the_guests() {
    let mut a = under_mgmt();
    guest_keyed(&mut a, HEADSET, None, 0x04);
    host_asked(&mut a, HEADSET, 0x0043);
    a.input(End::Host, &negative(HEADSET));
    assert_eq!(answer_r(&mut a), vec![negative(HEADSET)]);
    assert_eq!(drain(&mut a, End::Host), vec![r_answered(0x040c)]);
    assert_eq!(a.records().shared_peer(HEADSET), None);
}

/// Where the peer refuses the guest's key, its Authentication Complete is the arbiter's, which
/// asks R to authenticate the link again; H's answer to R's next request goes to R as it is,
/// and H's own pairing runs, ending the guest's claim.
#[test]
fn a_peer_that_refuses_the_guests_key_gets_the_hosts_own_reply() {
    let mut a = under_mgmt();
    guest_keyed(&mut a, HEADSET, None, 0x04);
    host_connects(&mut a, HEADSET, 0x0043);
    a.input(End::Host, &negative(HEADSET));
    drain(&mut a, End::Host);
    assert_eq!(answer_r(&mut a), vec![key_reply(HEADSET, GUEST_KEY)]);
    a.input(End::Real, &authentication_complete(0x06, 0x0043));
    assert!(drain(&mut a, End::Host).is_empty(), "the refusal is taken");
    assert_eq!(answer_r(&mut a), vec![command(0x0411, &[0x43, 0x00])]);
    assert!(drain(&mut a, End::Host).is_empty(), "and R's answer");
    a.input(End::Real, &key_request(HEADSET));
    assert_eq!(drain(&mut a, End::Host), vec![key_request(HEADSET)]);
    a.input(End::Host, &negative(HEADSET));
    assert_eq!(answer_r(&mut a), vec![negative(HEADSET)]);
    assert_eq!(drain(&mut a, End::Host), vec![r_answered(0x040c)]);
    let paired = key_notification(HEADSET, NEW_HOST_KEY, 0x05);
    a.input(End::Real, &paired);
    assert_eq!(drain(&mut a, End::Host), vec![paired]);
    assert_eq!(a.records().claim(HEADSET), None);
    assert_eq!(a.records().shared_peer(HEADSET), None);
}

/// The peer's own new key on a bridged link does not take the place of the key H holds: H's
/// reply with its key goes to R as it is, and H hears the peer's refusal. Once the host's user
/// removed the peer, H's own create to it uses the new key, which H then holds.
#[test]
fn the_peers_new_key_on_a_bridged_link_reaches_a_host_that_holds_none() {
    let mut a = under_mgmt();
    bridged(&mut a, HEADSET, 0x0042);
    a.input(End::Real, &key_notification(HEADSET, PEER_KEY, 0x04));
    link_ends(&mut a, 0x0042);
    host_connects(&mut a, HEADSET, 0x0043);
    hosts_key_refused(&mut a, HEADSET, 0x0043, HOST_KEY);
    link_ends(&mut a, 0x0043);
    host_connects(&mut a, HEADSET, 0x0044);
    a.input(End::Host, &negative(HEADSET));
    assert_eq!(drain(&mut a, End::Host), vec![replied(0x040c, HEADSET)]);
    assert_eq!(answer_r(&mut a), vec![key_reply(HEADSET, PEER_KEY)]);
    let done = authentication_complete(0, 0x0044);
    a.input(End::Real, &done);
    let given = key_notification(HEADSET, PEER_KEY, 0x04);
    assert_eq!(drain(&mut a, End::Host), vec![given, done]);
    let shared = a.records().shared(GUEST, HEADSET).unwrap();
    assert_eq!(shared.key, LinkKey(PEER_KEY));
    assert_eq!(shared.host_key, a.records().hash(&PEER_KEY));
    assert_eq!(shared.stand_in, Some(LinkKey(STAND_IN)));
}

/// Where the peer authenticates the host's link itself, R's Encryption Change turning
/// encryption on is the success that H hears the given key's notification ahead of.
#[test]
fn a_given_keys_notification_comes_ahead_of_the_encryption_change() {
    let mut a = under_mgmt();
    guest_keyed(&mut a, HEADSET, None, 0x05);
    host_connects(&mut a, HEADSET, 0x0043);
    a.input(End::Host, &negative(HEADSET));
    drain(&mut a, End::Host);
    assert_eq!(answer_r(&mut a), vec![key_reply(HEADSET, GUEST_KEY)]);
    let on = event(hci::ENCRYPTION_CHANGE, &[0, 0x43, 0x00, 0x01]);
    a.input(End::Real, &on);
    let given = key_notification(HEADSET, GUEST_KEY, 0x05);
    assert_eq!(drain(&mut a, End::Host), vec![given, on]);
    assert!(a.records().shared(GUEST, HEADSET).is_some());
}

/// No byte string of a key the host uses ever reaches the guest, on any path such a key takes
/// through the arbiter:
/// - the probe: H's Link Key Request Reply with its key is the arbiter's, answered to H;
/// - the bridge: H's key goes to R in place of the guest's Negative Reply, and the guest hears
///   a stand-in's Link Key Notification;
/// - the swap: the guest's reply with the stand-in goes to R with the key in its place, and the
///   guest hears R's answer, which carries no key;
/// - the host's own pairing: R's Link Key Notification of H's new key on the host's link goes
///   to H alone, and the stand-in names that key from then on, its notification not given again;
/// - the peer's own new key on a bridged link: kept in the service, not passed to the guest;
/// - the host's link given the shared key: H's Negative Reply, the arbiter's to R and the key's
///   notification go to R and H alone;
/// - the stored keys: the guest's Read Stored Link Key is refused, and R is not asked.
#[test]
fn a_guest_never_receives_bytes_of_a_host_key() {
    let mut a = under_mgmt();
    bridged(&mut a, HEADSET, 0x0042);
    link_ends(&mut a, 0x0042);
    stand_in_used(&mut a, HEADSET, 0x0043, Some(HOST_KEY));
    link_ends(&mut a, 0x0043);
    host_link(&mut a, HEADSET, 0x0044);
    a.input(End::Real, &key_notification(HEADSET, NEW_HOST_KEY, 0x05));
    link_ends(&mut a, 0x0044);
    stand_in_used(&mut a, HEADSET, 0x0045, Some(NEW_HOST_KEY));
    a.input(End::Real, &key_notification(HEADSET, PEER_KEY, 0x04));
    link_ends(&mut a, 0x0045);
    host_connects(&mut a, HEADSET, 0x0046);
    a.input(End::Host, &negative(HEADSET));
    assert_eq!(answer_r(&mut a), vec![key_reply(HEADSET, PEER_KEY)]);
    a.input(End::Real, &authentication_complete(0, 0x0046));
    link_ends(&mut a, 0x0046);
    a.input(End::Guest, &naming(0x0c0d, HEADSET, &[0x00]));
    assert!(a.next_packet(End::Real).is_none(), "R is not asked");
    assert_eq!(drain(&mut a, End::Guest).len(), 1);
    let heard = guest_heard();
    assert!(heard.len() > 10, "{} packets", heard.len());
    for key in [HOST_KEY, NEW_HOST_KEY, PEER_KEY] {
        for packet in &heard {
            let carries = packet.windows(16).any(|w| w == key);
            assert!(!carries, "{packet:02x?}");
        }
    }
}

/// The host's devices outlive a VM's end, wherever the service was when it ended: a new service
/// with the saved records, no guest linked, takes the request of a peer that the host paired
/// first and the guest after to the host. Its old key goes to R as it is, and the peer, which
/// took the guest's since, refuses it, which H hears. Once the host paired it again, H's new
/// key stands, and the peer's next request goes to it at once.
#[test]
fn a_gone_guests_peer_goes_to_the_host_that_paired_it_first() {
    let mut a = under_mgmt();
    guest_keyed(&mut a, HEADSET, Some(HOST_KEY), 0x04);
    let saved = Records::from_bytes(&a.records().to_bytes()).unwrap();
    let mut rig = Rig::with(Config::default(), Caps::default());
    rig.settle();
    let mut a = rig.a;
    a.load_records(saved);
    a.input(End::Host, &command(hci::RESET, &[]));
    answer_r(&mut a);
    a.input(End::Host, &negative(NOWHERE));
    drain(&mut a, End::Host);
    let request = connection_request(HEADSET);
    a.input(End::Real, &request);
    a.input(End::Host, &key_reply(HEADSET, HOST_KEY));
    assert_eq!(drain(&mut a, End::Host).last(), Some(&request));
    a.input(End::Host, &naming(0x0409, HEADSET, &[0x01]));
    answer_r(&mut a);
    drain(&mut a, End::Host);
    host_asked(&mut a, HEADSET, 0x0043);
    hosts_key_refused(&mut a, HEADSET, 0x0043, HOST_KEY);
    let paired = key_notification(HEADSET, NEW_HOST_KEY, 0x04);
    a.input(End::Real, &paired);
    assert_eq!(drain(&mut a, End::Host), vec![paired]);
    assert_eq!(a.records().claim(HEADSET), None);
    link_ends(&mut a, 0x0043);
    a.input(End::Real, &request);
    assert_eq!(drain(&mut a, End::Host), vec![request]);
}

/// A device only the guest paired, which the host connected while the VM was off, stays the
/// host's as the VM starts again: the guest hears of no link to it, and its create toward it is
/// answered ACL Connection Already Exists while the host has it. Once the host's link ended,
/// the guest connects to it with the key it kept, with no new pairing and no new key; the
/// device's next request then goes to the guest.
#[test]
fn a_device_of_the_vms_that_the_host_connected_connects_from_the_vm_again() {
    let mut a = under_mgmt();
    guest_keyed(&mut a, HEADSET, None, 0x04);
    vm_off(&mut a);
    let request = connection_request(HEADSET);
    host_connects(&mut a, HEADSET, 0x0043);
    a.input(End::Host, &negative(HEADSET));
    assert_eq!(answer_r(&mut a), vec![key_reply(HEADSET, GUEST_KEY)]);
    a.input(End::Real, &authentication_complete(0, 0x0043));
    drain(&mut a, End::Host);
    vm_on(&mut a);
    assert_eq!(a.peer_owner(HEADSET), Some(Stack::Host));
    assert!(drain(&mut a, End::Host).is_empty(), "the host's link stays");
    a.input(End::Guest, &command(0x0405, &create_connection(HEADSET)));
    assert!(a.next_packet(End::Real).is_none());
    let exists = status(0x0405, hci::ACL_EXISTS);
    assert_eq!(drain(&mut a, End::Guest), vec![exists]);
    link_ends(&mut a, 0x0043);
    guest_link(&mut a, HEADSET, 0x0044);
    authenticate(&mut a, 0x0044);
    key_asked(&mut a, HEADSET, Some(GUEST_KEY));
    a.input(End::Guest, &key_reply(HEADSET, GUEST_KEY));
    assert_eq!(answer_r(&mut a), vec![key_reply(HEADSET, GUEST_KEY)]);
    drain(&mut a, End::Guest);
    let done = authentication_complete(0, 0x0044);
    a.input(End::Real, &done);
    assert_eq!(drain(&mut a, End::Guest), vec![done], "no new key");
    link_ends(&mut a, 0x0044);
    a.input(End::Real, &request);
    assert_eq!(drain(&mut a, End::Guest), vec![request]);
    assert!(drain(&mut a, End::Host).is_empty());
}

/// Where the host paired the VM's device anew while the VM was off, the key the guest kept is
/// refused by the device once, which the guest hears, and the arbiter asks for nothing more.
/// The guest then says it has no key, as a stack that pairs again does, and connects by the
/// host's new pairing, hearing a stand-in for its key.
#[test]
fn a_device_the_host_paired_anew_connects_from_the_vm_after_one_refusal() {
    let mut a = under_mgmt();
    guest_keyed(&mut a, HEADSET, None, 0x04);
    vm_off(&mut a);
    host_link(&mut a, HEADSET, 0x0043);
    a.input(End::Real, &key_notification(HEADSET, NEW_HOST_KEY, 0x05));
    link_ends(&mut a, 0x0043);
    vm_on(&mut a);
    guest_link(&mut a, HEADSET, 0x0044);
    authenticate(&mut a, 0x0044);
    key_asked(&mut a, HEADSET, Some(NEW_HOST_KEY));
    a.input(End::Guest, &key_reply(HEADSET, GUEST_KEY));
    assert_eq!(answer_r(&mut a), vec![key_reply(HEADSET, GUEST_KEY)]);
    drain(&mut a, End::Guest);
    let refused = authentication_complete(0x06, 0x0044);
    a.input(End::Real, &refused);
    assert_eq!(drain(&mut a, End::Guest), vec![refused]);
    assert!(a.next_packet(End::Real).is_none(), "nothing goes again");
    authenticate(&mut a, 0x0044);
    key_asked(&mut a, HEADSET, Some(NEW_HOST_KEY));
    a.input(End::Guest, &negative(HEADSET));
    assert_eq!(answer_r(&mut a), vec![key_reply(HEADSET, NEW_HOST_KEY)]);
    drain(&mut a, End::Guest);
    let done = authentication_complete(0, 0x0044);
    a.input(End::Real, &done);
    let given = key_notification(HEADSET, STAND_IN, 0x05);
    assert_eq!(drain(&mut a, End::Guest), vec![given, done]);
}
