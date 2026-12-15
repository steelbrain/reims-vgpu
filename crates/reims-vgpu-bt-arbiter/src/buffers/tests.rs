use super::{Buffers, GUEST_SHARED_MOST, Refusal, Share, Shares, connects};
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

/// An LE pool of its own is split in half, the guest's rounded down, and the host keeps every
/// BR/EDR buffer; a shared pool gives the guest a quarter, at most two packets.
#[test]
fn an_le_pool_is_halved_and_a_shared_pool_gives_the_guest_two_at_most() {
    let own = Shares::split(8, 9);
    assert!(own.own_le);
    assert_eq!(own.host, Share { acl: 8, le: 5 });
    assert_eq!(own.guest, Share { acl: 0, le: 4 });
    assert_eq!(GUEST_SHARED_MOST, 2);
    for (acl, guest) in [(20, 2), (8, 2), (7, 1), (4, 1), (3, 0), (0, 0)] {
        let s = Shares::split(acl, 0);
        assert!(!s.own_le);
        assert_eq!(s.guest, Share { acl: guest, le: 0 }, "{acl}");
        assert_eq!((s.host.acl, s.host.le), (acl - guest, 0), "{acl}");
        assert_eq!(s.guest_connects(), guest > 0, "{acl}");
    }
    let one = Shares::split(8, 1);
    assert!(!one.guest_connects(), "an LE pool of one is the host's");
    assert!(Shares::split(8, 2).guest_connects());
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
