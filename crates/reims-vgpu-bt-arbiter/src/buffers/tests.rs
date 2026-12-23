use super::{Buffers, GUEST_BREDR_MOST, Refusal, Share, Shares, classic_connects, connects};
use crate::arbiter::Stack;
use crate::bounded::Full;
use crate::owners::Owners;

/// Owners with `guest` given to the guest; every other handle is the host's.
fn owners(guest: &[u16]) -> Owners {
    let mut o = Owners::new(16);
    for &h in guest {
        o.give(h, Stack::Guest).unwrap();
    }
    o
}

/// An LE pool of its own is split in half, the guest's rounded down; the BR/EDR pool gives the
/// guest a quarter, at most two packets, and one more for LE where LE shares it, and the host the
/// rest. The guest is told an LE pool with a packet in it wherever it may have an LE link.
#[test]
fn an_le_pool_is_halved_and_a_shared_pool_gives_the_guest_one_more() {
    let own = Shares::split(8, 9);
    assert!(own.own_le);
    assert_eq!(own.host, Share { acl: 6, le: 5 });
    assert_eq!(own.guest, Share { acl: 2, le: 4 });
    assert_eq!(GUEST_BREDR_MOST, 2);
    for (acl, guest) in [(20, 2), (8, 2), (7, 1), (4, 1), (3, 0), (0, 0)] {
        let s = Shares::split(acl, 0);
        assert!(!s.own_le);
        let le = u16::from(guest > 0);
        let both = guest + le;
        assert_eq!(s.guest, Share { acl: both, le: 0 }, "{acl}");
        assert_eq!(s.guest_told(), Share { acl: guest, le }, "{acl}");
        assert_eq!((s.host.acl, s.host.le), (acl - both, 0), "{acl}");
        assert_eq!(s.guest_connects(), guest > 0, "{acl}");
        assert_eq!(s.guest_classic(), guest > 0, "{acl}");
        let s = Shares::split(acl, 8);
        assert!(s.own_le);
        assert_eq!(s.guest, Share { acl: guest, le: 4 }, "{acl}");
        assert_eq!(s.guest_told(), s.guest, "{acl}");
        assert_eq!(
            s.host,
            Share {
                acl: acl - guest,
                le: 4
            },
            "{acl}"
        );
        assert!(s.guest_connects(), "{acl}");
        assert_eq!(s.guest_classic(), guest > 0, "{acl}");
    }
    let one = Shares::split(8, 1);
    assert!(!one.guest_connects(), "an LE pool of one is the host's");
    assert!(one.guest_classic(), "the BR/EDR pool apart");
    assert!(Shares::split(8, 2).guest_connects());
}

/// The guest's classic links count in its BR/EDR share: where LE has a pool of its own, apart
/// from its LE links, and where LE shares the pool, together with them.
#[test]
fn the_guests_classic_data_counts_in_its_br_edr_share() {
    let o = owners(&[1, 2]);
    let mut own = Buffers::new(Shares::split(8, 8), 16);
    own.opened(1, false).unwrap();
    own.opened(2, true).unwrap();
    for _ in 0..2 {
        assert_eq!(own.send(&o, Stack::Guest, 1), Ok(()));
    }
    assert_eq!(own.send(&o, Stack::Guest, 1), Err(Refusal::Full));
    assert_eq!(own.on_r(&o, Stack::Guest, false), 2);
    for _ in 0..4 {
        assert_eq!(own.send(&o, Stack::Guest, 2), Ok(()), "the LE pool apart");
    }
    assert_eq!(own.send(&o, Stack::Guest, 2), Err(Refusal::Full));
    own.completed(1, 1);
    assert_eq!(own.send(&o, Stack::Guest, 1), Ok(()));
    let mut shared = Buffers::new(Shares::split(8, 0), 16);
    shared.opened(1, false).unwrap();
    shared.opened(2, true).unwrap();
    assert_eq!(shared.send(&o, Stack::Guest, 1), Ok(()));
    assert_eq!(shared.send(&o, Stack::Guest, 2), Ok(()));
    assert_eq!(shared.send(&o, Stack::Guest, 1), Ok(()));
    assert_eq!(shared.send(&o, Stack::Guest, 1), Err(Refusal::Full));
    assert_eq!(shared.send(&o, Stack::Guest, 2), Err(Refusal::Full));
    assert_eq!(shared.on_r(&o, Stack::Guest, false), 3);
}

/// Both stacks stream on classic links, each past its share: R never holds more than its N
/// BR/EDR packets, the host 6 of 8 and the guest 2, or 5 and 3 where LE shares them, and each
/// completion gives back its own stack's room alone.
#[test]
fn r_never_holds_more_than_n_with_both_stacks_streaming() {
    for (le, guest) in [(0, 3), (8, 2)] {
        let o = owners(&[3]);
        let mut b = Buffers::new(Shares::split(8, le), 16);
        for h in 1..=3 {
            b.opened(h, false).unwrap();
        }
        let on_r = |b: &Buffers| b.on_r(&o, Stack::Host, false) + b.on_r(&o, Stack::Guest, false);
        for round in 0..20 {
            if round % 5 == 4 {
                b.completed(3, 1);
                assert_eq!(b.send(&o, Stack::Host, 1), Err(Refusal::Full), "{le}");
            }
            for (stack, handle) in [(Stack::Host, 1), (Stack::Host, 2), (Stack::Guest, 3)] {
                let _ = b.send(&o, stack, handle);
                assert!(on_r(&b) <= 8, "{le} {round}");
            }
        }
        assert_eq!(b.on_r(&o, Stack::Host, false), 8 - guest, "{le}");
        assert_eq!(b.on_r(&o, Stack::Guest, false), guest, "{le}");
    }
}

/// Below four BR/EDR packets the guest has no BR/EDR share, and so no classic link (Create
/// Connection and Accept Connection Request make one); its LE links go on where LE has a pool
/// of its own.
#[test]
fn a_guest_below_four_br_edr_buffers_has_no_classic_share() {
    for op in [0x0405, 0x0409] {
        assert!(classic_connects(op), "{op:#06x}");
    }
    for op in [0x0406_u16, 0x040a, 0x0408, 0x0428, 0x200d] {
        assert!(!classic_connects(op), "{op:#06x}");
    }
    let three = Shares::split(3, 8);
    assert_eq!(three.guest, Share { acl: 0, le: 4 });
    assert_eq!(three.host.acl, 3);
    assert!(!three.guest_classic());
    assert!(three.guest_connects(), "its LE pool apart");
    let four = Shares::split(4, 8);
    assert_eq!(four.guest.acl, 1);
    assert!(four.guest_classic());
    let shared = Shares::split(3, 0);
    assert!(!shared.guest_classic());
    assert!(!shared.guest_connects());
    assert!(Shares::split(8, 0).guest_classic());
}

/// A stack's packets past its share are refused, its own share alone counting; a completion
/// gives the room back, and a packet on a handle with no link is refused.
#[test]
fn a_stack_past_its_share_is_refused_until_r_completes() {
    let o = owners(&[1]);
    let mut b = Buffers::new(Shares::split(8, 8), 16);
    b.opened(1, true).unwrap();
    b.opened(2, true).unwrap();
    for _ in 0..4 {
        assert_eq!(b.send(&o, Stack::Guest, 1), Ok(()));
        assert_eq!(b.send(&o, Stack::Host, 2), Ok(()));
    }
    assert_eq!(b.send(&o, Stack::Guest, 1), Err(Refusal::Full));
    assert_eq!(b.send(&o, Stack::Host, 2), Err(Refusal::Full));
    assert_eq!(b.on_r(&o, Stack::Guest, true), 4);
    b.completed(1, 3);
    assert_eq!(b.on_r(&o, Stack::Guest, true), 1);
    for _ in 0..3 {
        assert_eq!(b.send(&o, Stack::Guest, 1), Ok(()));
    }
    assert_eq!(b.send(&o, Stack::Guest, 1), Err(Refusal::Full));
    assert_eq!(b.send(&o, Stack::Host, 9), Err(Refusal::NoLink));
    // A completion past what the link has on R takes it to none, never below.
    b.completed(2, 100);
    assert_eq!(b.on_r(&o, Stack::Host, true), 0);
}

/// Where LE has its own pool, the host's BR/EDR links count in the BR/EDR pool apart from its
/// LE links; where LE shares the pool, both count together.
#[test]
fn classic_links_count_in_the_br_edr_pool() {
    let o = owners(&[]);
    let mut own = Buffers::new(Shares::split(3, 2), 16);
    own.opened(1, false).unwrap();
    own.opened(2, true).unwrap();
    for _ in 0..3 {
        assert_eq!(own.send(&o, Stack::Host, 1), Ok(()));
    }
    assert_eq!(own.send(&o, Stack::Host, 1), Err(Refusal::Full));
    assert_eq!(own.send(&o, Stack::Host, 2), Ok(()), "the LE pool apart");
    assert_eq!(own.send(&o, Stack::Host, 2), Err(Refusal::Full));
    let mut shared = Buffers::new(Shares::split(3, 0), 16);
    shared.opened(1, false).unwrap();
    shared.opened(2, true).unwrap();
    for _ in 0..2 {
        assert_eq!(shared.send(&o, Stack::Host, 1), Ok(()));
    }
    assert_eq!(shared.send(&o, Stack::Host, 2), Ok(()));
    assert_eq!(shared.send(&o, Stack::Host, 2), Err(Refusal::Full));
    assert_eq!(shared.on_r(&o, Stack::Host, false), 3);
}

/// A link that ended frees its packets: R freed them (volume 4, part E, 7.7.5).
#[test]
fn a_closed_link_frees_its_packets() {
    let o = owners(&[1]);
    let mut b = Buffers::new(Shares::split(8, 2), 16);
    b.opened(1, true).unwrap();
    assert_eq!(b.send(&o, Stack::Guest, 1), Ok(()));
    assert_eq!(b.send(&o, Stack::Guest, 1), Err(Refusal::Full));
    b.closed(1);
    assert_eq!(b.send(&o, Stack::Guest, 1), Err(Refusal::NoLink));
    b.opened(1, true).unwrap();
    assert_eq!(b.send(&o, Stack::Guest, 1), Ok(()));
}

/// The links table holds its capacity and refuses the next link; a link it holds is made
/// again in place.
#[test]
fn the_links_table_past_capacity_refuses() {
    let mut b = Buffers::new(Shares::split(8, 8), 2);
    assert_eq!(b.opened(1, true), Ok(()));
    assert_eq!(b.opened(2, false), Ok(()));
    assert_eq!(b.opened(3, true), Err(Full));
    assert_eq!(b.opened(2, true), Ok(()));
    assert_eq!(b.len(), 2);
}

/// Creates and connectable advertising give a link; scannable or non-connectable advertising
/// does not.
#[test]
fn creates_and_connectable_advertising_connect() {
    assert!(connects(0x200d, &[]));
    assert!(connects(0x2043, &[]));
    for kind in [0x00, 0x01, 0x04] {
        let params = [0xa0, 0, 0xa0, 0, kind, 0, 0];
        assert!(connects(0x2006, &params), "{kind}");
    }
    for kind in [0x02, 0x03] {
        let params = [0xa0, 0, 0xa0, 0, kind, 0, 0];
        assert!(!connects(0x2006, &params), "{kind}");
    }
    assert!(connects(0x2036, &[1, 0x13, 0x00]));
    assert!(!connects(0x2036, &[1, 0x12, 0x00]));
    assert!(!connects(0x200c, &[1, 0]));
}

/// A link its stack's Reset ended stays, forgotten, until its end frees it: its Disconnect is
/// given once, to that stack alone, and a link R makes again on its handle is a new one.
#[test]
fn a_forgotten_link_is_disconnected_once() {
    let mut b = Buffers::new(Shares::split(8, 8), 16);
    b.opened(1, true).unwrap();
    b.opened(2, true).unwrap();
    assert!(!b.forget(9, Stack::Guest), "no such link");
    assert!(b.forget(1, Stack::Guest));
    assert!(b.forgotten(1));
    assert!(!b.forgotten(2));
    assert_eq!(b.to_disconnect(Stack::Host), None);
    assert_eq!(b.to_disconnect(Stack::Guest), Some(1));
    assert_eq!(b.to_disconnect(Stack::Guest), None, "once");
    assert!(b.forget(1, Stack::Guest));
    assert_eq!(b.to_disconnect(Stack::Guest), None, "still once");
    b.opened(1, true).unwrap();
    assert!(!b.forgotten(1), "a new link on its handle");
    assert!(b.forget(1, Stack::Guest));
    b.closed(1);
    assert!(!b.forgotten(1));
    assert_eq!(b.handles().collect::<Vec<_>>(), vec![2]);
}

/// The ACL bytes of a packet on `handle` carrying `n`.
fn packet(handle: u16, n: u8) -> Vec<u8> {
    let [lo, hi] = handle.to_le_bytes();
    vec![lo, hi, 1, 0, n]
}

/// After the host's Reset, its packets past its room while its forgotten link has packets on R
/// are held, and go to R in order as R frees room; a packet sent while some are held queues
/// behind them, though R has room.
#[test]
fn held_packets_go_to_r_in_order_as_forgotten_ones_free() {
    let o = owners(&[]);
    let mut b = Buffers::new(Shares::split(3, 0), 16);
    b.opened(1, false).unwrap();
    for _ in 0..2 {
        assert_eq!(b.send(&o, Stack::Host, 1), Ok(()));
    }
    assert!(b.forget(1, Stack::Host));
    b.opened(2, false).unwrap();
    assert_eq!(b.send(&o, Stack::Host, 2), Ok(()));
    assert_eq!(b.send(&o, Stack::Host, 2), Err(Refusal::Full));
    assert_eq!(b.hold(Stack::Host, 2, packet(2, 1)), Ok(()));
    assert!(b.release(&o).is_empty(), "R has no room");
    b.completed(1, 1);
    assert_eq!(b.send(&o, Stack::Host, 2), Err(Refusal::Full), "behind");
    assert_eq!(b.hold(Stack::Host, 2, packet(2, 2)), Ok(()));
    assert_eq!(b.release(&o), vec![packet(2, 1)]);
    assert_eq!(b.closed(1), 0);
    assert_eq!(b.release(&o), vec![packet(2, 2)]);
    assert_eq!(b.held(Stack::Host), 0);
    assert_eq!(b.on_r(&o, Stack::Host, false), 3);
}

/// Each queue holds its stack's share of its pool and refuses the next packet; a stack past its
/// share with nothing of a forgotten link's on R is refused at once; and a held LE packet never
/// holds back the host's BR/EDR data, whose pool is apart.
#[test]
fn the_hold_past_its_bound_refuses() {
    let o = owners(&[]);
    let mut b = Buffers::new(Shares::split(2, 4), 16);
    b.opened(1, true).unwrap();
    for _ in 0..2 {
        assert_eq!(b.send(&o, Stack::Host, 1), Ok(()));
    }
    assert_eq!(b.send(&o, Stack::Host, 1), Err(Refusal::Full));
    let past = b.hold(Stack::Host, 1, packet(1, 0));
    assert_eq!(past, Err(Refusal::Full), "no Reset ended a link");
    assert!(b.forget(1, Stack::Host));
    b.opened(2, true).unwrap();
    b.opened(3, false).unwrap();
    assert_eq!(b.send(&o, Stack::Host, 2), Err(Refusal::Full));
    for n in 0..2 {
        assert_eq!(b.hold(Stack::Host, 2, packet(2, n)), Ok(()));
    }
    let past = b.hold(Stack::Host, 2, packet(2, 2));
    assert_eq!(past, Err(Refusal::PastHold));
    assert_eq!(b.held(Stack::Host), 2);
    assert_eq!(b.send(&o, Stack::Host, 3), Ok(()), "the BR/EDR pool apart");
}

/// A link that ends takes its held packets with it, counted back, before R can make a link on
/// its handle again; a stack's Reset flushes its queues.
#[test]
fn held_packets_go_with_their_link_or_their_stacks_reset() {
    let o = owners(&[5, 7]);
    let mut b = Buffers::new(Shares::split(8, 4), 16);
    for (h, stack) in [(4, Stack::Host), (5, Stack::Guest)] {
        b.opened(h, true).unwrap();
        for _ in 0..2 {
            assert_eq!(b.send(&o, stack, h), Ok(()));
        }
        assert!(b.forget(h, stack));
        b.opened(h + 2, true).unwrap();
        for n in 0..2 {
            assert_eq!(b.hold(stack, h + 2, packet(h + 2, n)), Ok(()));
        }
    }
    assert_eq!(b.closed(6), 2, "the host's new link ended");
    assert_eq!((b.held(Stack::Host), b.held(Stack::Guest)), (0, 2));
    b.opened(6, true).unwrap();
    b.completed(4, 2);
    assert!(b.release(&o).is_empty(), "none to the new link");
    b.flush(Stack::Guest);
    b.completed(5, 2);
    assert!(b.release(&o).is_empty());
    assert_eq!(b.held(Stack::Guest), 0);
}
