use super::{
    MAGIC, MAX_HOST_KEYS, MAX_IDENTITIES, MAX_PEERS, MAX_SHARED, NOT_RECORDS, OUT_OF_RANGE,
    PAST_BOUNDS, Records, TRAILING, TRUNCATED, siphash,
};
use crate::arbiter::Stack;
use crate::records::{LinkKey, Shared};

/// SipHash's reference key: the bytes 0 to 15, as two little-endian words.
const K0: u64 = 0x0706_0504_0302_0100;
const K1: u64 = 0x0f0e_0d0c_0b0a_0908;

/// Guest identities.
const GUEST: [u8; 6] = [0xc1, 0x02, 0x03, 0x04, 0x05, 0x06];
const OTHER: [u8; 6] = [0xc7, 0x08, 0x09, 0x0a, 0x0b, 0x0c];
/// A peer.
const HEADSET: [u8; 6] = [0x11, 0x12, 0x13, 0x14, 0x15, 0x16];

/// Link keys.
const HOST_KEY: [u8; 16] = [0x5a; 16];
const NEW_HOST_KEY: [u8; 16] = [0x6b; 16];
const STAND_IN: [u8; 16] = [0xc3; 16];
const GUEST_KEY: [u8; 16] = [0x7c; 16];

/// The peer numbered `i`.
fn peer(i: usize) -> [u8; 6] {
    let [a, b, ..] = i.to_le_bytes();
    [0x50, 0x51, 0x52, 0x53, a, b]
}

/// [`HOST_KEY`] shared, with the guest holding [`STAND_IN`] for it, and `last` holding the
/// peer's link last.
fn shared(r: &Records, last: Stack) -> Shared {
    Shared {
        stand_in: Some(LinkKey(STAND_IN)),
        key: LinkKey(HOST_KEY),
        key_type: 0x04,
        host_key: r.hash(&HOST_KEY),
        last,
        order: 0,
    }
}

/// SipHash-2-4 gives the reference implementation's answers under its key: for no bytes, and
/// for the 15 bytes 0 to 14.
#[test]
fn siphash_gives_the_reference_answers() {
    assert_eq!(siphash(K0, K1, &[]), 0x726f_db47_dd0e_0e31);
    let fifteen: Vec<u8> = (0..15u8).collect();
    assert_eq!(siphash(K0, K1, &fifteen), 0xa129_ca61_49be_45e5);
}

/// A guest's pairing makes its claim, with the host's key then; another guest's pairing with
/// the peer ends the first guest's claim, and the host's own pairing ends every claim.
#[test]
fn a_pairing_moves_a_peers_claim() {
    let mut r = Records::new([7; 16]);
    r.guest_paired(GUEST, HEADSET, Some(5));
    let (id, claim) = r.claim(HEADSET).unwrap();
    assert_eq!(id, r.hash(&GUEST));
    assert_eq!(claim.host_key, Some(5));
    r.guest_paired(OTHER, HEADSET, None);
    assert_eq!(r.claim(HEADSET).map(|(id, _)| id), Some(r.hash(&OTHER)));
    assert_eq!(r.guests.len(), 1, "the first guest has no claim left");
    r.host_keyed(HEADSET, 9, true);
    assert_eq!(r.claim(HEADSET), None);
    assert_eq!(r.host_key(HEADSET), Some(9));
}

/// A guest's Negative Reply ends its claim, a probe's Negative Reply the host's key, and a
/// forgotten identity's claims all end; each change is flagged once for the runner to save.
#[test]
fn claims_and_host_keys_end() {
    let mut r = Records::new([7; 16]);
    assert!(!r.take_changed());
    r.guest_paired(GUEST, HEADSET, None);
    assert!(r.take_changed());
    assert!(!r.take_changed());
    r.guest_forgot(GUEST, HEADSET);
    assert_eq!(r.claim(HEADSET), None);
    assert!(r.take_changed());
    r.guest_forgot(GUEST, HEADSET);
    assert!(!r.take_changed(), "nothing to forget");
    r.host_keyed(HEADSET, 3, false);
    r.host_unkeyed(HEADSET);
    assert_eq!(r.host_key(HEADSET), None);
    r.guest_paired(GUEST, HEADSET, None);
    r.forget(GUEST);
    assert_eq!(r.claim(HEADSET), None);
}

/// A probe's answer of the key the host was known to hold changes nothing; a new key replaces
/// it but leaves the guests' claims, which the inbound decision weighs against it.
#[test]
fn a_probed_host_key_keeps_the_claims() {
    let mut r = Records::new([7; 16]);
    r.guest_paired(GUEST, HEADSET, Some(4));
    r.take_changed();
    r.host_keyed(HEADSET, 4, false);
    assert!(r.take_changed(), "first seen");
    r.host_keyed(HEADSET, 4, false);
    assert!(!r.take_changed(), "the same key");
    r.host_keyed(HEADSET, 8, false);
    assert_eq!(r.host_key(HEADSET), Some(8));
    assert!(r.claim(HEADSET).is_some());
}

/// The records come back from their bytes as they were; bytes that are not records, are cut
/// short, hold more than the records keep or run past their end are refused.
#[test]
fn records_round_trip_through_their_bytes() {
    let mut r = Records::new([3; 16]);
    r.guest_paired(GUEST, HEADSET, Some(1));
    r.guest_paired(OTHER, peer(1), None);
    r.host_keyed(peer(2), 2, true);
    r.take_changed();
    let bytes = r.to_bytes();
    assert_eq!(Records::from_bytes(&bytes), Ok(r.clone()));
    assert_eq!(Records::from_bytes(b"not records"), Err(NOT_RECORDS));
    let short = &bytes[..bytes.len() - 1];
    assert_eq!(Records::from_bytes(short), Err(TRUNCATED));
    let mut longer = bytes.clone();
    longer.push(0);
    assert_eq!(Records::from_bytes(&longer), Err(TRAILING));
    let mut too_many = MAGIC.to_vec();
    too_many.extend_from_slice(&[0; 24]);
    let past = u32::try_from(MAX_IDENTITIES + 1).unwrap();
    too_many.extend_from_slice(&past.to_le_bytes());
    assert_eq!(Records::from_bytes(&too_many), Err(PAST_BOUNDS));
}

/// Each of the records' tables is bounded: past its bound, the oldest entry goes.
#[test]
fn the_records_drop_their_oldest_past_their_bounds() {
    let mut r = Records::new([5; 16]);
    for i in 0..=MAX_PEERS {
        r.guest_paired(GUEST, peer(i), None);
    }
    let mine = r.guests.get(&r.hash(&GUEST)).map(|p| p.len());
    assert_eq!(mine, Some(MAX_PEERS));
    assert_eq!(r.claim(peer(0)), None, "the oldest claim went");
    assert!(r.claim(peer(MAX_PEERS)).is_some());
    for i in 0..=MAX_HOST_KEYS {
        r.host_keyed(peer(i), 1, false);
    }
    assert_eq!(r.host.len(), MAX_HOST_KEYS);
    assert_eq!(r.host_key(peer(0)), None, "the oldest host key went");
    for i in 0..=MAX_IDENTITIES {
        let [a, b, ..] = i.to_le_bytes();
        r.guest_paired([0xc0, 0, 0, 0, a, b], peer(1000 + i), None);
    }
    assert_eq!(r.guests.len(), MAX_IDENTITIES);
    assert!(
        !r.guests.contains_key(&r.hash(&GUEST)),
        "the stalest identity went"
    );
}

/// A shared key ends every guest's claim on its peer and another guest's share of it; the side
/// holding the peer's link is kept, the host's new pairing is the shared key, a guest's own
/// pairing with the peer and its identity's end end the share, and the shares are bounded.
#[test]
fn sharing_a_key_ends_the_peers_claims_and_other_shares() {
    let mut r = Records::new([7; 16]);
    r.guest_paired(GUEST, HEADSET, None);
    r.share(OTHER, HEADSET, shared(&r, Stack::Guest));
    assert_eq!(r.claim(HEADSET), None, "the claim ended");
    assert!(r.shared(OTHER, HEADSET).is_some());
    r.share(GUEST, HEADSET, shared(&r, Stack::Host));
    assert_eq!(r.shared(OTHER, HEADSET), None, "one guest per peer");
    let (id, s) = r.shared_peer(HEADSET).unwrap();
    assert_eq!((id, s.last), (r.hash(&GUEST), Stack::Host));
    r.take_changed();
    r.held(HEADSET, Stack::Guest);
    assert!(r.take_changed());
    assert_eq!(r.shared(GUEST, HEADSET).map(|s| s.last), Some(Stack::Guest));
    r.host_paired(HEADSET, LinkKey(NEW_HOST_KEY), 0x05);
    let s = r.shared(GUEST, HEADSET).unwrap();
    assert_eq!((s.key, s.key_type), (LinkKey(NEW_HOST_KEY), 0x05));
    assert_eq!(s.host_key, r.hash(&NEW_HOST_KEY));
    assert_eq!(s.stand_in, Some(LinkKey(STAND_IN)));
    r.guest_paired(OTHER, HEADSET, None);
    assert_eq!(r.shared_peer(HEADSET), None, "a guest pairing ends it");
    r.share(GUEST, HEADSET, shared(&r, Stack::Guest));
    r.forget(GUEST);
    assert_eq!(r.shared_peer(HEADSET), None, "so does its identity's end");
    for i in 0..=MAX_SHARED {
        r.share(GUEST, peer(i), shared(&r, Stack::Guest));
    }
    assert_eq!(r.shared.len(), MAX_SHARED);
    assert_eq!(r.shared_peer(peer(0)), None, "the oldest share went");
}

/// The shared keys and the host's key types come back from the records' bytes as they were; a
/// flag out of its range is refused.
#[test]
fn the_shared_keys_round_trip_through_the_bytes() {
    let mut r = Records::new([3; 16]);
    r.host_paired(HEADSET, LinkKey(HOST_KEY), 0x08);
    r.host_keyed(peer(1), 4, false);
    r.share(GUEST, HEADSET, shared(&r, Stack::Guest));
    let held = Shared {
        stand_in: None,
        ..shared(&r, Stack::Host)
    };
    r.share(OTHER, peer(2), held);
    r.take_changed();
    let bytes = r.to_bytes();
    let back = Records::from_bytes(&bytes).unwrap();
    assert_eq!(back, r);
    assert_eq!(back.host_key_type(HEADSET), Some(0x08));
    assert_eq!(back.host_key_type(peer(1)), None);
    let mut wrong = bytes.clone();
    let at = wrong.len() - 9;
    wrong[at] = 2;
    assert_eq!(Records::from_bytes(&wrong), Err(OUT_OF_RANGE));
}

/// A link key's debug form shows none of its bytes.
#[test]
fn a_link_keys_debug_shows_no_bytes() {
    let shown = format!("{:?}", LinkKey(HOST_KEY));
    assert_eq!(shown, "LinkKey(..)");
    let r = Records::new([3; 16]);
    let shown = format!("{:?}", shared(&r, Stack::Guest));
    assert!(!shown.contains("90, 90"), "{shown}");
}

/// A guest's claim keeps the guest's key and its type, through the bytes too: the claim made
/// again keeps them, and the same key given with no type keeps the type; another key given
/// with no type has none.
#[test]
fn a_guests_claim_keeps_its_key_through_the_bytes() {
    let mut r = Records::new([5; 16]);
    r.guest_paired(GUEST, HEADSET, None);
    r.guest_key(GUEST, HEADSET, LinkKey(GUEST_KEY), Some(0x05));
    r.guest_paired(GUEST, HEADSET, Some(4));
    r.guest_key(GUEST, HEADSET, LinkKey(GUEST_KEY), None);
    let (_, claim) = r.claim(HEADSET).unwrap();
    assert_eq!(claim.key, Some(LinkKey(GUEST_KEY)));
    assert_eq!(claim.key_type, Some(0x05));
    r.guest_paired(OTHER, peer(1), None);
    r.take_changed();
    let back = Records::from_bytes(&r.to_bytes()).unwrap();
    assert_eq!(back, r);
    r.guest_key(GUEST, HEADSET, LinkKey(HOST_KEY), None);
    let (_, claim) = r.claim(HEADSET).unwrap();
    assert_eq!(claim.key, Some(LinkKey(HOST_KEY)));
    assert_eq!(claim.key_type, None);
}
