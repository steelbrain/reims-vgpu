use super::*;
use crate::frame::{Data, FULL, PERIODIC};
use crate::sequence::{Sequence, Slots};

const ME: Address = Address([2, 0, 0, 0, 0, 1]);
const PEER: Address = Address([2, 0, 0, 0, 0, 2]);
const GROUP: Address = Address([0x33, 0x33, 0, 0, 0, 0xfb]);
const ALL: Served = Served {
    channel: 6,
    slots: Slots::ALL,
};

/// A frame of the peer's, whose window 0 started at `zero`, there in `slots` of channel 6.
fn peer_says(slots: Slots, zero: u64, now: u64) -> Vec<u8> {
    node_says(PEER, slots, zero, now)
}

fn node_says(node: Address, slots: Slots, zero: u64, now: u64) -> Vec<u8> {
    let served = Served { channel: 6, slots };
    let mut elements = Vec::new();
    element::add(
        &mut elements,
        element::SEQUENCE,
        &Sequence::one(6, slots).bytes(),
    );
    let t = Template::whole(PERIODIC, &elements, served).unwrap();
    frame::write_action(
        Address::ALL,
        node,
        &t.at(now, &Clock::new(zero), &Standing::alone(node)),
    )
}

fn events(end: &mut End, now: u64) -> Vec<Event> {
    std::iter::from_fn(|| end.next_event(now))
        .filter(|e| !matches!(e, Event::Clock(_)))
        .collect()
}

/// Every frame `end` sends until `until`, with its time, each acknowledged at once.
fn sends(end: &mut End, now: &mut u64, until: u64) -> Vec<(u64, Send)> {
    let mut all = Vec::new();
    while *now < until {
        while let Some(s) = end.next_frame(*now) {
            end.sent(s.number, true, *now);
            all.push((*now, s));
        }
        *now += 100;
    }
    all
}

#[test]
fn a_packet_waits_until_its_node_is_here() {
    let mut end = End::new(ME, ALL, 0);
    // The peer visits channel 6 in slot 8, and its round started 20,000 later than ours.
    end.heard(
        &peer_says(Slots(1 << 8), 20_000, 30_000),
        30_000,
        true,
        None,
    );
    let mut now = 30_000;
    end.packet(PEER, &[0x60; 1400], now).unwrap();
    let sent = sends(&mut end, &mut now, ROUND);
    assert_eq!(sent.len(), 1);
    let start = 20_000 + 8 * SLOT;
    let at = sent[0].0;
    assert!(
        (start + GUARD..start + GUARD + 2 * TU).contains(&at),
        "{at}"
    );
    assert_eq!(sent[0].1.one, Some(PEER));
}

#[test]
fn a_silent_node_cannot_hold_up_multicast() {
    let mut end = End::new(ME, ALL, 0);
    end.heard(&peer_says(Slots::ALL, 0, 0), 0, true, None);
    let start = crate::peers::SILENT;
    end.packet(PEER, &[0x60; 100], start).unwrap();
    end.packet(GROUP, &[0x60; 100], start).unwrap();
    let mut now = start;
    let sent = sends(&mut end, &mut now, start + DATA_WAITS + 100);
    assert_eq!((sent.len(), end.counts().late), (1, 1));
    assert_eq!((sent[0].0, sent[0].1.one), (start, None));
}

#[test]
fn multicast_that_never_went_out_gets_one_turn_with_a_listener() {
    // Five rounds leave the silent peer in the table. Both the first attempt and the
    // retry on its return must work just as they do with an initially empty table.
    for stale in [false, true] {
        let mut end = End::new(ME, ALL, 0);
        if stale {
            end.heard(&peer_says(Slots::ALL, 0, 0), 0, true, None);
        }
        let start = 5 * ROUND;
        let packet = [0x60; 100];
        end.packet(GROUP, &packet, start).unwrap();
        let first = end.next_frame(start).unwrap();
        assert_eq!(first.one, None);
        // The service had no node to give a copy to.
        end.sent(first.number, false, start);
        assert!(end.next_frame(start).is_none());
        assert!(end.next_frame(start + SLOT).is_none());
        let now = start + 2 * SLOT;
        end.heard(&peer_says(Slots(1 << 3), 0, now), now, true, None);
        let open = now + SLOT + GUARD;
        assert!(end.next_frame(open - 1).is_none());
        let copy = end.next_frame(open).unwrap();
        assert_eq!(copy.one, None);
        assert!(copy.bytes.ends_with(&packet));
        end.sent(copy.number, false, open);
        assert_eq!(end.held(), 0);
        assert!(end.tried().iter().all(|slot| slot.frames == 0));
    }
}

#[test]
fn multicast_that_went_out_or_had_a_listener_does_not_go_again() {
    for known in [false, true] {
        let mut end = End::new(ME, ALL, 0);
        let here = peer_says(Slots::ALL, 0, GUARD);
        if known {
            end.heard(&here, GUARD, true, None);
        }
        end.packet(GROUP, &[0x60; 100], GUARD).unwrap();
        let first = end.next_frame(GUARD).unwrap();
        end.sent(first.number, !known, GUARD);
        end.heard(&here, GUARD, true, None);
        assert!(end.next_frame(GUARD).is_none());
        assert_eq!(end.held(), 0);
    }
}

#[test]
fn multicast_waiting_for_a_listener_has_a_limit_and_its_original_deadline() {
    let mut end = End::new(ME, ALL, 0);
    for _ in 0..MOST_WAITING {
        end.packet(GROUP, &[0x60; 100], 0).unwrap();
        let frame = end.next_frame(0).unwrap();
        end.sent(frame.number, false, 0);
    }
    assert_eq!(end.held(), MOST_WITH_RADIO);
    end.packet(PEER, &[0x60; 100], 100).unwrap();
    assert!(end.next_frame(DATA_WAITS).is_none());
    assert_eq!(end.held(), 1);
    assert_eq!(end.counts().late, MOST_WITH_RADIO as u64);

    let mut end = End::new(ME, ALL, 0);
    end.packet(GROUP, &[0x60; 100], 0).unwrap();
    let first = end.next_frame(0).unwrap();
    end.sent(first.number, false, SLOT);
    end.heard(
        &peer_says(Slots::ALL, 0, DATA_WAITS),
        DATA_WAITS,
        true,
        None,
    );
    assert!(end.next_frame(DATA_WAITS).is_none());
    assert_eq!(end.counts().late, 1);
}

#[test]
fn a_group_waits_for_an_absent_node_until_it_falls_silent() {
    let mut end = End::new(ME, ALL, 0);
    let other = Address([2, 0, 0, 0, 0, 3]);
    end.heard(&node_says(other, Slots::ALL, 0, 0), 0, true, None);
    end.heard(&peer_says(Slots(1 << 8), 0, SLOT), SLOT, true, None);
    // Only PEER is still known. Its next visit would be after it falls silent.
    let now = SLOT + crate::peers::SILENT - 1;
    let _ = events(&mut end, now);
    end.packet(GROUP, &[0x60; 100], now).unwrap();
    assert!(end.next_frame(now).is_none());
    assert_eq!(end.wakes_at(now), now + 1);
    assert_eq!(end.next_frame(now + 1).unwrap().one, None);
}

#[test]
fn a_group_can_reach_one_node_while_another_is_changing_channel() {
    let mut end = End::new(ME, ALL, 0);
    let other = Address([2, 0, 0, 0, 0, 3]);
    end.heard(&peer_says(Slots(0b11), 0, 0), 0, true, None);
    end.heard(&node_says(other, Slots(0b1110), 0, 0), 0, true, None);
    // The first node stays through slot one. The second stays longer but is just arriving.
    end.packet(other, &[0x60; 100], SLOT).unwrap();
    end.packet(GROUP, &[0x60; 100], SLOT).unwrap();
    assert_eq!(end.next_frame(SLOT).unwrap().one, None);
    assert!(end.next_frame(SLOT).is_none());
    assert_eq!(end.next_frame(SLOT + GUARD).unwrap().one, Some(other));
}

#[test]
fn a_burst_stops_before_the_node_leaves_and_goes_on_a_round_later() {
    let mut end = End::new(ME, ALL, 0);
    end.heard(&peer_says(Slots(1 << 8), 0, 0), 0, true, None);
    for _ in 0..80 {
        end.packet(PEER, &[0x60; 1400], 0).unwrap();
    }
    // A radio that takes as long as a frame lasts.
    let mut busy = 0;
    let mut out = Vec::new();
    for now in (0..2 * ROUND - SLOT).step_by(100) {
        end.heard(&peer_says(Slots(1 << 8), 0, now), now, true, None);
        if now >= busy
            && let Some(s) = end.next_frame(now)
        {
            busy = now + airtime(s.bytes.len());
            out.push(busy);
            end.sent(s.number, true, now);
        }
    }
    let (first, second): (Vec<u64>, Vec<u64>) = out.iter().partition(|t| **t < 9 * SLOT);
    assert!(first.len() > 40 && first.len() < 80, "{}", first.len());
    assert!(first.iter().all(|t| *t <= 9 * SLOT - GUARD));
    assert_eq!(first.len() + second.len(), 80);
    assert!(second.iter().all(|t| *t > ROUND + 8 * SLOT));
}

#[test]
fn slots_in_a_row_are_one_stay() {
    let mut end = End::new(ME, ALL, 0);
    let slots = Slots(0b111 << 8);
    let mut out = Vec::new();
    let mut busy = 0;
    for now in (0..12 * SLOT).step_by(100) {
        if now % (2 * SLOT) == 0 {
            end.heard(&peer_says(slots, 0, now), now, true, None);
        }
        if end.waiting.len() < 4 {
            end.packet(PEER, &[0x60; 1400], now).unwrap();
        }
        if now >= busy
            && let Some(s) = end.next_frame(now)
        {
            out.push(now);
            busy = now + airtime(s.bytes.len());
            end.sent(s.number, true, now);
        }
    }
    let frame = airtime(1500);
    assert!((8 * SLOT + GUARD..8 * SLOT + GUARD + frame).contains(&out[0]));
    let last = *out.last().unwrap();
    assert!((11 * SLOT - GUARD - 3 * frame..11 * SLOT - GUARD).contains(&last));
    let most = out.windows(2).map(|w| w[1] - w[0]).max().unwrap();
    assert!(most < 2 * frame, "no pause between two slots, {most}");
}

#[test]
fn the_radio_is_given_no_more_than_it_may_hold() {
    let mut end = End::new(ME, ALL, 0);
    end.heard(&peer_says(Slots::ALL, 0, 0), 0, true, None);
    for _ in 0..2 * MOST_WITH_RADIO {
        end.packet(PEER, &[0x60; 100], 0).unwrap();
    }
    let now = GUARD;
    let given: Vec<_> = std::iter::from_fn(|| end.next_frame(now)).collect();
    assert_eq!(given.len(), MOST_WITH_RADIO);
    end.sent(given[0].number, false, now);
    assert!(end.next_frame(now).is_some());
    assert!(end.next_frame(now).is_none());
    // A radio that never answers holds the link up for a round alone.
    assert!(end.next_frame(now + ROUND).is_some());
    assert_eq!(end.counts().lost, MOST_WITH_RADIO as u64);
}

/// The number of the packet in one of the guest's frames, by its last byte.
fn which(s: &Send) -> u8 {
    *s.bytes.last().unwrap()
}

#[test]
fn a_packet_its_node_did_not_acknowledge_goes_again_before_those_behind_it() {
    let mut end = End::new(ME, ALL, 0);
    end.heard(&peer_says(Slots::ALL, 0, 0), 0, true, None);
    for n in 0..20 {
        end.packet(PEER, &[n; 100], 0).unwrap();
    }
    let now = GUARD;
    let given: Vec<_> = std::iter::from_fn(|| end.next_frame(now)).collect();
    // Three are lost, and their outcomes come in no order.
    for (s, heard) in given.iter().map(|s| (s, !matches!(which(s), 2 | 3 | 5))) {
        if heard {
            end.sent(s.number, true, now + 900);
        }
    }
    for n in [5, 2, 3] {
        end.sent(given[n].number, false, now + 1_100);
    }
    let again: Vec<_> = std::iter::from_fn(|| end.next_frame(now + 1_100)).collect();
    let order: Vec<_> = again.iter().map(which).collect();
    assert_eq!(order, [2, 3, 5, 16, 17, 18, 19]);
    again
        .iter()
        .for_each(|s| end.sent(s.number, true, now + 2_000));
    assert_eq!((end.held(), end.counts().unheard), (0, 0));
    let first = end.tried()[0];
    assert_eq!((first.frames, first.unheard), (23, 3));
    assert_eq!(first.took, 13 * 900 + 3 * 1_100 + 7 * 900);
}

#[test]
fn a_packet_is_not_tried_without_end() {
    let mut end = End::new(ME, ALL, 0);
    end.packet(PEER, &[1; 100], 0).unwrap();
    let (mut out, mut said) = (Vec::new(), 0);
    for now in (0..8 * SLOT).step_by(100) {
        if now >= said {
            end.heard(&peer_says(Slots::ALL, 0, now), now, true, None);
            said = now + 100_000;
        }
        // A radio that refuses each at once.
        while let Some(s) = end.next_frame(now) {
            out.push(now / SLOT);
            end.sent(s.number, false, now);
        }
    }
    assert_eq!(out, [0, 0, 1, 2]);
    assert_eq!((end.held(), end.counts().unheard), (0, 1));
}

/// The node says that it is there in two slots, and leaves 15 ms before their end.
#[test]
fn what_a_node_that_leaves_early_missed_has_its_next_stay() {
    let mut end = End::new(ME, ALL, 0);
    let slots = Slots(0b11 << 8);
    let (mut waits, mut came) = (0..120, Vec::new());
    let (mut busy, mut said) = (0, 0);
    for now in (0..4 * ROUND).step_by(100) {
        if now >= said {
            end.heard(&peer_says(slots, 0, now), now, true, None);
            said = now + 100_000;
        }
        if end.held() < 30
            && let Some(n) = waits.next()
        {
            end.packet(PEER, &[n; 1400], now).unwrap();
        }
        if now >= busy
            && let Some(s) = end.next_frame(now)
        {
            busy = now + airtime(s.bytes.len());
            let there = now % ROUND < 10 * SLOT - 15_000;
            end.sent(s.number, there, busy);
            if there {
                came.push(which(&s));
            }
        }
    }
    assert_eq!(came, (0..120).collect::<Vec<_>>(), "each once, in order");
    let (eighth, ninth) = (end.tried()[8], end.tried()[9]);
    assert_eq!((eighth.unheard, end.counts().unheard), (0, 0));
    assert!(ninth.unheard > 5, "{ninth:?}");
}

#[test]
fn a_packet_for_a_node_that_does_not_come_is_let_go_of() {
    let mut end = End::new(ME, ALL, 0);
    end.packet(PEER, &[0x60; 100], 0).unwrap();
    let mut now = 0;
    assert_eq!(sends(&mut end, &mut now, DATA_WAITS + 200), []);
    assert_eq!(end.counts().late, 1);
    assert!(end.waiting.is_empty());
}

/// What finds no room stays the caller's, the guest's own frames still find some, and a node that
/// left holds the queue for [`DATA_WAITS`] alone.
#[test]
fn a_full_queue_takes_no_packet_until_there_is_room() {
    let mut end = End::new(ME, ALL, 0);
    for _ in 0..MOST_WAITING {
        end.packet(PEER, &[0x60; 100], 0).unwrap();
    }
    assert_eq!(end.packet(PEER, &[0x60; 100], 0), Err(Full));
    assert_eq!(end.packet(GROUP, &[0x60; 100], 0), Err(Full));
    // One that would not go out anyway needs no room.
    assert_eq!(end.packet(PEER, &[], 0), Ok(()));
    let mut ask = |id| end.action(id, PEER, FULL, &[], When::WithPeer, 0, 0);
    for id in 0..FOR_ACTIONS {
        assert_eq!(ask(id as u32), Ok(Ok(())));
    }
    assert_eq!(ask(0), Ok(Err(Full)));
    assert_eq!(end.held(), MOST_WAITING + FOR_ACTIONS);

    assert_eq!(end.next_frame(DATA_WAITS), None);
    assert_eq!(end.counts().late, MOST_WAITING as u64);
    assert_eq!(events(&mut end, DATA_WAITS).len(), FOR_ACTIONS);
    assert_eq!(end.packet(GROUP, &[0x60; 100], DATA_WAITS), Ok(()));
}

#[test]
fn each_single_frame_has_one_outcome() {
    let mut end = End::new(ME, ALL, 0);
    let now = SLOT / 2;
    let mut ask = |id, when, within| {
        end.action(id, PEER, FULL, &[], when, within, now)
            .unwrap()
            .unwrap();
    };
    ask(1, When::Now, 0);
    ask(2, When::Now, 0);
    ask(3, When::WithPeer, 5_000);
    ask(4, When::Slot(16383, 0), 0); // the slot before this one
    let a = end.next_frame(now).unwrap();
    let b = end.next_frame(now).unwrap();
    end.sent(a.number, true, now);
    end.sent(b.number, false, now);
    end.sent(b.number, true, now); // twice, as no radio should
    let later = now + 5_000;
    assert_eq!(end.next_frame(later), None);
    let mut got = events(&mut end, later);
    got.sort_by_key(|e| match e {
        Event::Sent(id, _) => *id,
        _ => 0,
    });
    let outcomes = [
        Outcome::Heard,
        Outcome::Unheard,
        Outcome::Expired,
        Outcome::Expired,
    ];
    let expected: Vec<_> = (1..)
        .zip(outcomes)
        .map(|(n, o)| Event::Sent(n, o))
        .collect();
    assert_eq!(got, expected);
}

#[test]
fn a_frame_for_a_slot_goes_out_in_it() {
    let mut end = End::new(ME, ALL, 0);
    let when = When::Slot(3, 9_000);
    end.action(7, PEER, FULL, &[], when, 0, 100)
        .unwrap()
        .unwrap();
    let mut now = 100;
    let sent = sends(&mut end, &mut now, ROUND);
    assert_eq!(sent.len(), 1);
    assert_eq!(
        sent[0].0,
        3 * SLOT + 9_000 + (100 - (3 * SLOT + 9_000) % 100) % 100
    );
}

#[test]
fn the_periodic_frame_goes_out_in_time_and_the_repeated_one_in_its_slots() {
    let mut end = End::new(ME, ALL, 0);
    let mut elements = Vec::new();
    element::add(&mut elements, element::VERSION, &[0x34, 1]);
    end.periodic(PERIODIC, &elements, 110, 0).unwrap();
    end.repeated(FULL, &elements, 32_768, Slots(0b1001))
        .unwrap();
    let mut now = 0;
    let sent = sends(&mut end, &mut now, ROUND);
    let of = |kind: u8| -> Vec<u64> {
        let is = |s: &Send| s.bytes[30] == kind;
        sent.iter()
            .filter(|(_, s)| is(s))
            .map(|(t, _)| *t)
            .collect()
    };
    assert_eq!(
        of(PERIODIC).len(),
        10,
        "every 112,640 microseconds of a round"
    );
    let slots: Vec<_> = of(FULL).iter().map(|t| t / SLOT).collect();
    assert_eq!(slots, [0, 3]);
    assert!(of(FULL).iter().all(|t| t % SLOT >= 32_768));
    end.periodic(PERIODIC, &[], 110, now).unwrap();
    end.repeated(FULL, &[], 0, Slots::ALL).unwrap();
    assert_eq!(sends(&mut end, &mut now, 3 * ROUND), []);
}

#[test]
fn a_period_of_nothing_does_not_fill_the_air() {
    let mut end = End::new(ME, ALL, 0);
    let mut elements = Vec::new();
    element::add(&mut elements, element::VERSION, &[0x34, 1]);
    end.periodic(PERIODIC, &elements, 0, 0).unwrap();
    let mut now = 0;
    assert_eq!(sends(&mut end, &mut now, ROUND).len(), 64);
}

#[test]
fn the_guest_gets_what_is_for_it_once_and_nothing_from_strangers() {
    let mut end = End::new(ME, ALL, 0);
    let data = |to, count| frame::write_data(to, PEER, count, &[0x60; 48]);
    end.heard(&data(ME, 0), 1, true, None);
    assert_eq!((events(&mut end, 1), end.counts().strangers), (vec![], 1));
    let body = peer_says(Slots::ALL, 0, 2);
    end.heard(&body, 2, false, Some(-55));
    end.heard(&data(ME, 1), 3, true, None);
    let mut again = data(ME, 1);
    again[1] |= 0x08;
    end.heard(&again, 4, true, None);
    end.heard(&data(Address([2, 0, 0, 0, 0, 9]), 2), 5, true, None);
    let action = Event::Action {
        at: 2,
        exact: false,
        signal: Some(-55),
        from: PEER,
        again: false,
        body: body[24..].to_vec(),
    };
    let packet = Event::Packet {
        to: ME,
        from: PEER,
        packet: vec![0x60; 48],
    };
    assert_eq!(events(&mut end, 6), [action, packet]);
    // The guest's own frames, as its radio may hand them back.
    end.heard(&frame::write_data(PEER, ME, 0, &[0x60; 48]), 7, true, None);
    assert_eq!(events(&mut end, 7), []);
}

#[test]
fn the_guest_is_told_the_time_once_a_second_and_when_it_changes() {
    let mut end = End::new(ME, ALL, 1_000);
    let Some(Event::Clock(t)) = end.next_event(1_000) else {
        panic!()
    };
    assert_eq!((t.start, t.slot, t.master, t.served), (1_000, 0, ME, ALL));
    assert_eq!(end.next_event(500_000), None);
    assert!(matches!(end.next_event(1_001_000), Some(Event::Clock(_))));
    end.follow(Standing::alone(PEER));
    let now = 1_100_000;
    end.heard(&peer_says(Slots::ALL, 7_000, now), now, true, None);
    let Some(Event::Clock(t)) = end.next_event(now) else {
        panic!()
    };
    assert_eq!((t.master, t.slot), (PEER, 16));
    assert!(t.start.abs_diff(7_000 + 16 * SLOT as i64) <= TU);
}

#[test]
fn events_the_guest_leaves_are_bounded_and_outcomes_are_kept() {
    let mut end = End::new(ME, ALL, 0);
    for n in 0..2 * MOST_EVENTS as u64 {
        end.heard(&peer_says(Slots::ALL, 0, n), n, true, None);
    }
    end.action(5, PEER, FULL, &[], When::Now, 0, 0)
        .unwrap()
        .unwrap();
    let s = end.next_frame(5).unwrap();
    end.sent(s.number, true, 5);
    assert_eq!(end.next_event(5), Some(Event::Sent(5, Outcome::Heard)));
    assert_eq!(events(&mut end, 5).len(), MOST_EVENTS);
    assert_eq!(end.counts().events, MOST_EVENTS as u64);
}

#[test]
fn a_caller_that_sleeps_until_told_sends_as_much_as_one_that_asks_all_the_time() {
    let run = |sleeps: bool| {
        let mut end = End::new(ME, ALL, 0);
        let mut elements = Vec::new();
        element::add(&mut elements, element::VERSION, &[0x34, 1]);
        end.periodic(PERIODIC, &elements, 110, 0).unwrap();
        end.repeated(FULL, &elements, 32_768, Slots(1 << 2))
            .unwrap();
        let (mut now, mut turns, mut said) = (0, 0, 0);
        let mut sent = Vec::new();
        for _ in 0..30 {
            end.packet(PEER, &[0x60; 1400], 0).unwrap();
        }
        while now < 2 * ROUND {
            if now >= said {
                end.heard(&peer_says(Slots(1 << 8), 0, now), now, true, None);
                said = now + 100_000;
            }
            while end.next_event(now).is_some() {}
            while let Some(s) = end.next_frame(now) {
                end.sent(s.number, true, now);
                sent.push(s.bytes.len());
            }
            turns += 1;
            let next = if sleeps {
                end.wakes_at(now).max(now + 1)
            } else {
                now + 100
            };
            now = next.min(said.max(now + 1));
        }
        sent.sort_unstable();
        (sent, turns)
    };
    let ((awake, _), (asleep, turns)) = (run(false), run(true));
    assert_eq!(awake, asleep);
    assert!(turns < 300, "{turns}");
}

/// When a packet that waits since 30 TU goes to the peer, there in `slots` of a round that began
/// `off` after ours, for a caller that comes back when it is told or, if it doesn't sleep, all the
/// time. `says` is when the peer is heard once more, with a round that began `then` after ours.
fn goes_at(slots: Slots, off: i64, says: Option<(u64, i64)>, sleeps: bool) -> Option<u64> {
    let zero = |off: i64| (ROUND * 100).checked_add_signed(off).unwrap();
    let start = zero(0);
    let mut end = End::new(ME, ALL, start);
    let mut now = start + 30 * TU;
    end.heard(&peer_says(slots, zero(off), now), now, true, None);
    end.packet(PEER, &[0x60; 90], now).unwrap();
    let mut says = says.map(|(at, then)| (start + at, zero(then)));
    while now < start + 2 * ROUND {
        if let Some((at, zero)) = says
            && now >= at
        {
            // A node that is far from where it was is believed the second time.
            for _ in 0..2 {
                end.heard(&peer_says(slots, zero, now), now, true, None);
            }
            says = None;
        }
        while end.next_event(now).is_some() {}
        if end.next_frame(now).is_some() {
            return Some(now - start);
        }
        let next = if sleeps {
            let next = end.wakes_at(now);
            assert!(next > now, "it would not sleep at {now}");
            next
        } else {
            now + 16
        };
        now = says.map_or(next, |(at, _)| next.min(at));
    }
    None
}

#[test]
fn a_caller_that_sleeps_until_told_meets_a_node_by_that_node_s_own_time() {
    const OFF: i64 = 2 * TU as i64;
    let eight = 8 * SLOT + GUARD;
    // Two TU after ours: at our own guard the node is not yet past its own, and it is gone by the
    // time our next slot is.
    let at = goes_at(Slots(1 << 8), OFF, None, true);
    assert_eq!(at, Some(eight + 2 * TU));
    for slots in [1 << 8, 0b11 << 8, 1 << 15 | 1, 0b101 << 6] {
        for off in [-30_000, -OFF, -1, 0, 1, 1000, OFF, 30_000, 60_000] {
            let slots = Slots(slots);
            let (asleep, awake) = [true, false].map(|s| goes_at(slots, off, None, s)).into();
            let (asleep, awake) = (asleep.unwrap(), awake.unwrap());
            assert!(
                (awake - 16..=awake).contains(&asleep),
                "{slots:?} {off}: {asleep}, not {awake}"
            );
        }
    }
    // The node's time is another while the packet waits.
    let says = Some((200 * TU, OFF));
    let at = goes_at(Slots(1 << 8), 20_000, says, true);
    assert_eq!(at, Some(eight + 2 * TU));
}

#[test]
fn a_caller_with_nothing_to_do_now_sleeps() {
    // A radio that is elsewhere in the first slots, and a caller that takes no events.
    let served = Served {
        channel: 6,
        slots: Slots(1 << 8),
    };
    let mut end = End::new(ME, served, 0);
    let mut elements = Vec::new();
    element::add(&mut elements, element::VERSION, &[0x34, 1]);
    end.periodic(PERIODIC, &elements, 110, 0).unwrap();
    for now in (0..8 * SLOT).step_by(1000) {
        assert_eq!(end.next_frame(now), None);
        assert!(end.wakes_at(now) > now, "at {now}");
    }
    assert!(end.next_frame(8 * SLOT + GUARD).is_some());
}

#[test]
fn an_aggregate_gives_the_guest_its_own_packets_alone() {
    let mut end = End::new(ME, ALL, 0);
    end.heard(&peer_says(Slots::ALL, 0, 0), 0, true, None);
    events(&mut end, 0);
    // One frame that holds one packet for the guest and one for another node.
    let mut f = frame::write_data(ME, PEER, 0, &[]);
    f.truncate(24);
    f[0] = 0x88;
    f.extend([0x80, 0]);
    for to in [ME, Address([2, 0, 0, 0, 0, 9])] {
        let body = &frame::write_data(to, PEER, 0, &[0x60; 40])[24..];
        f.extend(to.0);
        f.extend(PEER.0);
        f.extend(56_u16.to_be_bytes());
        f.extend(body);
        f.extend([0, 0]);
    }
    let Is::Data(Data { packets, .. }) = frame::read(&f).unwrap().is else {
        panic!()
    };
    assert_eq!(packets.len(), 2);
    end.heard(&f, 1, true, None);
    let packet = Event::Packet {
        to: ME,
        from: PEER,
        packet: vec![0x60; 40],
    };
    assert_eq!(events(&mut end, 1), [packet]);
}

/// What the guest has of the frames that a card hands on as `heard`, each a packet of a frame with
/// that number, and whether that says it was sent again; and how the end counted them. A card that
/// takes a joined frame apart leaves the bit of such a frame there where `marked`.
fn has(marked: bool, heard: &[(u16, bool, &[u8])]) -> (Vec<Vec<u8>>, Came) {
    let mut end = End::new(ME, ALL, 0);
    end.heard(&peer_says(Slots::ALL, 0, 0), 0, true, None);
    events(&mut end, 0);
    for (number, again, packet) in heard {
        let whole = frame::write_data(ME, PEER, 0, packet);
        let (head, body) = whole.split_at(24);
        let mut f = head.to_vec();
        (f[0], f[1]) = (0x88, u8::from(*again) << 3);
        f[22..24].copy_from_slice(&number.to_le_bytes());
        f.extend([u8::from(marked) << 7, 0]);
        if marked {
            f.extend(ME.0);
            f.extend(PEER.0);
            f.extend((body.len() as u16).to_be_bytes());
        }
        f.extend(body);
        end.heard(&f, 1, true, None);
    }
    let packets = events(&mut end, 1).into_iter().map(|e| match e {
        Event::Packet { packet, .. } => packet,
        e => panic!("{e:?}"),
    });
    (packets.collect(), end.came())
}

#[test]
fn a_joined_frame_s_packets_come_once_each_whether_or_not_it_was_sent_again() {
    let packets: [&[u8]; 3] = [&[0x60; 40], &[0x61; 40], &[0x62; 1500]];
    let sent = |number, again| packets.map(|p| (number, again, p));
    let came = |frames: u64, copies| Came {
        joined: frames,
        parts: 3 * frames,
        copies,
    };
    let all = packets.map(<[u8]>::to_vec).to_vec();
    let twice = [all.clone(), all.clone()].concat();
    for marked in [false, true] {
        let has = |heard: &[_]| has(marked, heard);
        assert_eq!(has(&sent(16, false)), (all.clone(), came(1, 0)), "new");
        let next = [sent(16, false), sent(32, true)].concat();
        assert_eq!(has(&next), (twice.clone(), came(2, 0)), "after a loss");
        let copied = [sent(16, false), sent(16, true)].concat();
        assert_eq!(has(&copied), (all.clone(), came(1, 3)), "a copy");
        // The card missed the last of them the first time.
        let part = [&sent(16, false)[..2], &sent(16, true)].concat();
        assert_eq!(has(&part), (all.clone(), came(1, 2)), "in part");
        let plain = [(16, false, packets[0]), (16, true, packets[0])];
        assert_eq!(has(&plain), (vec![packets[0].to_vec()], came(0, 1)));
    }
}

#[test]
fn a_guest_s_frame_that_can_t_go_is_counted_by_its_cause() {
    let mut end = End::new(ME, ALL, 0);
    end.heard(&peer_says(ALL.slots, 0, 0), 0, true, None);
    let frame = |from: Address, protocol: u16, packet: &[u8]| {
        let mut f = [PEER.0, from.0].concat();
        f.extend(protocol.to_be_bytes());
        f.extend(packet);
        f
    };
    let packet = [0x60; 60];
    // A frame with the link's own header in it, as macOS 13 hands them over: a length for a type.
    let mut wrapped = frame(
        ME,
        68,
        &[0xaa, 0xaa, 3, 0x00, 0x17, 0xf2, 8, 0, 3, 4, 0, 0, 0, 0],
    );
    wrapped.extend([0x86, 0xdd]);
    wrapped.extend(packet);
    for bad in [
        vec![2; 13],
        wrapped,
        frame(ME, 0x0800, &packet),
        frame(PEER, frame::IPV6, &packet),
        frame(ME, frame::IPV6, &[]),
        frame(ME, frame::IPV6, &[0x60; frame::LONGEST_PACKET + 1]),
    ] {
        end.ethernet(&bad, 0).unwrap();
    }
    let counts = Counts {
        guest_short: 1,
        guest_protocol: 2,
        guest_source: 1,
        guest_length: 2,
        ..Counts::default()
    };
    assert_eq!(end.counts(), counts);
    assert!(sends(&mut end, &mut 0, ROUND).is_empty());

    end.ethernet(&frame(ME, frame::IPV6, &packet), ROUND)
        .unwrap();
    assert_eq!(sends(&mut end, &mut { ROUND }, 2 * ROUND).len(), 1);
    assert_eq!(end.counts(), counts, "one that goes counts for nothing");
}

#[test]
fn a_radio_that_moves_sends_where_its_node_is_and_says_so() {
    let mut end = End::new(ME, ALL, 0);
    let mut now = 0;
    // The peer is on channel 6 in slot 8, and on 149 in slots 0 to 3.
    let mut sequence = Sequence::one(6, Slots(1 << 8)).bytes();
    for slot in 0..4 {
        sequence[6 + 2 * slot..][..2].copy_from_slice(&[149, 124]);
    }
    let (mut elements, of_peer) = (Vec::new(), Clock::new(0));
    let mut timers = Clock::timers(6, &Sequence::read(&sequence).unwrap());
    of_peer.write(0, 6, &mut timers);
    element::add(&mut elements, element::TIMERS, &timers);
    element::add(&mut elements, element::SEQUENCE, &sequence);
    let mut body = frame::begin_body(PERIODIC);
    body.extend(&elements);
    end.heard(
        &frame::write_action(Address::ALL, PEER, &body),
        0,
        true,
        None,
    );
    end.periodic(PERIODIC, &[], 110, 0).unwrap();
    let mut own = Vec::new();
    element::add(&mut own, element::VERSION, &[0x34, 1]);
    end.periodic(PERIODIC, &own, 110, 0).unwrap();
    let there = Served {
        channel: 149,
        slots: Slots::ALL,
    };
    end.serve(there);
    end.packet(PEER, &[0x60; 1400], now).unwrap();
    let sent = sends(&mut end, &mut now, SLOT);
    let data = sent.iter().find(|(_, s)| s.one.is_some());
    assert!(data.unwrap().0 < 2 * GUARD, "it goes in slot 0, not in 8");
    let (_, all) = sent.iter().find(|(_, s)| s.one.is_none()).unwrap();
    let Is::Action(a) = frame::read(&all.bytes).unwrap().is else {
        panic!("no action frame");
    };
    let said = element::first(&a.elements, element::SEQUENCE).unwrap();
    assert_eq!(Sequence::read(said.value).unwrap().on(149), Slots::ALL);
    let told = std::iter::from_fn(|| end.next_event(now)).find_map(|e| match e {
        Event::Clock(time) => Some(time.served),
        _ => None,
    });
    assert_eq!(told, Some(there));
}

const TCP: u8 = 6;
const UDP: u8 = 17;

/// A packet of `len` bytes from port `port`, whose last three bytes are its number.
fn packet_of(carries: u8, port: u16, len: usize, number: u32) -> Vec<u8> {
    let mut p = vec![0; len];
    p[0] = 0x60;
    p[6] = carries;
    p[8..40].fill(0xfe);
    p[40..42].copy_from_slice(&port.to_be_bytes());
    p[len - 3..].copy_from_slice(&number.to_be_bytes()[1..]);
    p
}

/// Whose the packet in one of the guest's frames is, and its number.
fn whose(s: &Send) -> (u16, u32) {
    let n = s.bytes.last_chunk::<3>().unwrap();
    let port = s.bytes.windows(34).position(|w| w[..32] == [0xfe; 32]);
    let port = port.map_or(0, |at| {
        u16::from_be_bytes([s.bytes[at + 32], s.bytes[at + 33]])
    });
    (port, u32::from_be_bytes([0, n[0], n[1], n[2]]))
}

/// A radio that takes as long for a frame as that keeps the air.
struct Air {
    end: End,
    busy: u64,
    said: u64,
    slots: Slots,
}

impl Air {
    fn new(slots: Slots) -> Air {
        Air {
            end: End::new(ME, ALL, 0),
            busy: 0,
            said: 0,
            slots,
        }
    }

    /// The frame that is out at `now`, if one is.
    fn at(&mut self, now: u64) -> Option<Send> {
        if now >= self.said {
            self.end
                .heard(&peer_says(self.slots, 0, now), now, true, None);
            self.said = now + 100_000;
        }
        let send = (now >= self.busy).then(|| self.end.next_frame(now))??;
        self.busy = now + airtime(send.bytes.len());
        self.end.sent(send.number, true, now);
        Some(send)
    }
}

/// How long each packet of a sound waited, in milliseconds, in order: 88 a second of 812 bytes, by
/// their own connection or the pictures', which have 60 packets waiting all the time.
fn sound_beside_pictures(slots: Slots, own: bool) -> Vec<u64> {
    const EACH: u64 = 11_400;
    let mut air = Air::new(slots);
    let (mut sounds, mut pictures, mut waited) = (0, 0, Vec::new());
    for now in (0..20 * ROUND).step_by(100) {
        while air.end.held() < 60 {
            let picture = packet_of(TCP, 1, 1400, pictures);
            air.end.packet(PEER, &picture, now).unwrap();
            pictures += 1;
        }
        if now >= u64::from(sounds) * EACH {
            let (carries, port) = if own { (UDP, 2) } else { (TCP, 1) };
            let sound = packet_of(carries, port, 812, sounds);
            air.end.packet(PEER, &sound, now).unwrap();
            sounds += 1;
        }
        if let Some(s) = air.at(now)
            && s.bytes.len() < 1000
        {
            assert_eq!(whose(&s).1, waited.len() as u32, "in order");
            waited.push((now - waited.len() as u64 * EACH) / 1000);
        }
    }
    assert_eq!(air.end.counts().late, 0);
    waited.sort_unstable();
    waited
}

#[test]
fn a_sound_does_not_wait_behind_pictures() {
    let most = |waited: &[u64], percent: usize| waited[(waited.len() - 1) * percent / 100];
    // With the pictures' packets it stands behind all of them, as all once did.
    let before = sound_beside_pictures(Slots::ALL, false);
    assert!(most(&before, 50) >= 50, "{}", most(&before, 50));
    let now = sound_beside_pictures(Slots::ALL, true);
    // Three packets of a turn that has begun, and the one on the air.
    assert!(most(&now, 100) <= 6, "{}", most(&now, 100));
}

/// The node is there in 11 slots of 16, and the longest that it is not is two in a row.
#[test]
fn a_sound_waits_for_its_node_and_not_behind_pictures_too() {
    let slots = Slots(0b1111_0011_1101_0011);
    let away = 2 * SLOT / 1000 + 2 * GUARD / 1000;
    let before = sound_beside_pictures(slots, false);
    let now = sound_beside_pictures(slots, true);
    let late = |waited: &[u64]| waited.iter().filter(|w| **w > 85).count() * 100 / waited.len();
    assert!(before.last().unwrap() > &(away + 50), "{before:?}");
    // What came while the node was away goes at once: 13 packets, the pictures' turns between them.
    assert!(now.last().unwrap() <= &(away + 10), "{now:?}");
    assert!(late(&before) > 35, "{}", late(&before));
    assert!(late(&now) < 15, "{}", late(&now));
}

/// Every order in which packets go that are of one connection, or that aren't told apart, is the one
/// they came in, with the radio's losses too.
#[test]
fn one_connection_alone_has_the_order_it_came_in() {
    let mut fragment = packet_of(TCP, 1, 1400, 0);
    fragment[6] = 44;
    let odd = [0x60; 1400].to_vec();
    for like in [packet_of(TCP, 1, 1400, 0), fragment, odd] {
        let mut end = End::new(ME, ALL, 0);
        end.heard(&peer_says(Slots::ALL, 0, 0), 0, true, None);
        // Those without ports differ in what would be the ports, and in who sends.
        let plain = like[6] == TCP;
        let (mut given, mut out) = (0..200_u8, Vec::new());
        for now in (GUARD..GUARD + 6 * SLOT).step_by(1_000) {
            if let Some(n) = given.next() {
                let mut packet = like.clone();
                if !plain {
                    packet[40] = n;
                }
                *packet.last_mut().unwrap() = n;
                end.packet(PEER, &packet, now).unwrap();
            }
            if let Some(s) = end.next_frame(now) {
                let heard = now % 7_000 != 0;
                end.sent(s.number, heard, now);
                if heard {
                    out.push(which(&s));
                }
            }
        }
        assert_eq!(out, (0..200).collect::<Vec<_>>());
    }
}

/// A fragment without ports isn't told from others of its kind, and goes beside its connection's
/// whole packets, none lost, none before one of its own that came first.
#[test]
fn fragments_wait_in_one_line() {
    let mut end = End::new(ME, ALL, 0);
    end.heard(&peer_says(Slots::ALL, 0, 0), 0, true, None);
    for n in 0..60 {
        let mut packet = packet_of(UDP, n % 3, 1400, n.into());
        if n % 3 == 0 {
            packet[6] = 44;
        }
        end.packet(PEER, &packet, 0).unwrap();
    }
    let mut now = GUARD;
    let sent = sends(&mut end, &mut now, 3 * GUARD);
    let mut of = [const { Vec::new() }; 3];
    for (_, s) in &sent {
        let (port, number) = whose(s);
        of[usize::from(port)].push(number);
    }
    for (port, numbers) in (0..).zip(of) {
        let came = (0..20).map(|n| 3 * n + port);
        assert_eq!(numbers, came.collect::<Vec<u32>>());
    }
}

/// Two files have the air by halves, each in turns of several packets, however long the packets are.
#[test]
fn two_files_take_turns_of_several_packets() {
    let mut air = Air::new(Slots::ALL);
    let (mut had, mut waits) = ([0; 2], [0; 2]);
    let (mut turns, mut last, mut count) = (0, 0, 0);
    for now in (0..2 * ROUND).step_by(100) {
        // The second's packets are half as long, and as many of each wait.
        for (n, len) in [1400, 700].into_iter().enumerate() {
            while waits[n] < 50 {
                let packet = packet_of(TCP, n as u16 + 1, len, count);
                air.end.packet(PEER, &packet, now).unwrap();
                (waits[n], count) = (waits[n] + 1, count + 1);
            }
        }
        if let Some(s) = air.at(now) {
            let (port, _) = whose(&s);
            had[usize::from(port) - 1] += airtime(s.bytes.len());
            waits[usize::from(port) - 1] -= 1;
            turns += u64::from(port != last);
            last = port;
        }
    }
    let all: u64 = had.iter().sum();
    assert!(all / turns > 3_500, "{turns} turns of {all}");
    let part = had[0] * 100 / all;
    assert!((48..53).contains(&part), "{had:?}");
}

/// A program that has a thousand connections is let in as far as before, and a sound beside them,
/// which can't be told from one more of them, waits no longer than behind all that wait.
#[test]
fn a_thousand_connections_neither_grow_the_queue_nor_hold_up_another() {
    let mut air = Air::new(Slots::ALL);
    let (mut next, mut sound, mut refused) = (0_u32, None, 0);
    let mut waited = Vec::new();
    for now in (0..8 * ROUND).step_by(100) {
        // Room for the sound, which comes to the same door.
        while air.end.held() < MOST_WAITING - 1 {
            let port = 1000 + (next % 1000) as u16;
            let packet = packet_of(TCP, port, 1400, next);
            air.end.packet(PEER, &packet, now).unwrap();
            next += 1;
        }
        if sound.is_none() && now % 50_000 == 0 {
            let packet = packet_of(UDP, 2, 812, 0);
            air.end.packet(PEER, &packet, now).unwrap();
            sound = Some(now);
            let more = packet_of(TCP, 3, 1400, 0);
            refused += u32::from(air.end.packet(PEER, &more, now) == Err(Full));
        }
        if let Some(s) = air.at(now)
            && whose(&s).0 == 2
        {
            waited.push((now - sound.take().unwrap()) / 1000);
        }
    }
    assert_eq!(
        refused as usize,
        waited.len() + usize::from(sound.is_some())
    );
    assert_eq!(air.end.counts().late, 0);
    // The air is asked every 100 us, and a turn that has begun goes on.
    let each = airtime(1430).next_multiple_of(100);
    let all = (MOST_WAITING as u64 * each + 5_000) / 1000;
    waited.sort_unstable();
    assert!(*waited.last().unwrap() <= all, "{waited:?}, all: {all}");
}

/// The link's own frames and a group's go when all that came before them went, and before all that
/// came after them.
#[test]
fn what_is_for_all_and_the_links_own_frames_keep_their_place() {
    let mut end = End::new(ME, ALL, 0);
    end.heard(&peer_says(Slots::ALL, 0, 0), 0, true, None);
    let now = GUARD;
    let both = |end: &mut End, n| {
        for port in [1, 1, 1, 1, 1, 1, 2] {
            let packet = packet_of(TCP, port, 1400, n);
            end.packet(PEER, &packet, now).unwrap();
        }
    };
    both(&mut end, 0);
    end.packet(GROUP, &packet_of(UDP, 3, 200, 0), now).unwrap();
    both(&mut end, 1);
    end.action(7, PEER, FULL, &[], When::Now, 0, now)
        .unwrap()
        .unwrap();
    both(&mut end, 2);
    let mut at = now;
    let sent = sends(&mut end, &mut at, now + GUARD);
    let of = |s: &Send| match s.one {
        None => 100,
        Some(_) if s.bytes.len() < 1000 => 200,
        Some(_) => whose(s).1,
    };
    let order: Vec<_> = sent.iter().map(|(_, s)| of(s)).collect();
    let part = |n| [n; 7];
    let want = [&part(0)[..], &[100], &part(1), &[200], &part(2)].concat();
    assert_eq!(order, want);
}

/// A connection that has much waiting, beside others that never stop, loses nothing by its turns.
#[test]
fn what_waits_long_goes_in_the_order_it_came() {
    // One slot in four, so that the queue is long.
    let mut air = Air::new(Slots(0x1111));
    for n in 0..200 {
        air.end
            .packet(PEER, &packet_of(TCP, 1, 1400, n), 0)
            .unwrap();
    }
    let (mut next, mut first) = (0, 0);
    for now in (0..4 * ROUND).step_by(100) {
        while air.end.held() < MOST_WAITING && next < 5_000 {
            let port = 2 + (next % 6) as u16;
            let packet = packet_of(UDP, port, 1400, next);
            air.end.packet(PEER, &packet, now).unwrap();
            next += 1;
        }
        if let Some(s) = air.at(now)
            && whose(&s).0 == 1
        {
            assert_eq!(whose(&s).1, first);
            first += 1;
        }
    }
    assert_eq!(first, 200, "{:?}", air.end.counts());
}

/// A stream that has the next packet there each time the one before went gets no more than its half
/// of the air, however little waits.
#[test]
fn a_stream_with_one_packet_at_a_time_does_not_shut_out_another() {
    let mut air = Air::new(Slots::ALL);
    let (mut had, mut waits, mut count) = ([0; 2], [0; 2], 0);
    for now in (0..2 * ROUND).step_by(100) {
        for (n, most) in [1, 60].into_iter().enumerate() {
            while waits[n] < most {
                let packet = packet_of(TCP, n as u16 + 1, 1400, count);
                air.end.packet(PEER, &packet, now).unwrap();
                (waits[n], count) = (waits[n] + 1, count + 1);
            }
        }
        if let Some(s) = air.at(now) {
            let n = usize::from(whose(&s).0) - 1;
            (had[n], waits[n]) = (had[n] + 1, waits[n] - 1);
        }
    }
    let part = had[0] * 100 / (had[0] + had[1]);
    assert!((35..=55).contains(&part), "{had:?}");
}

/// As while the host joins a network, which takes the radio off the card for a moment.
#[test]
fn a_radio_on_no_slot_sends_nothing_and_loses_nothing() {
    let mut end = End::new(ME, ALL, 0);
    end.heard(&peer_says(Slots::ALL, 0, 0), 0, true, None);
    let mut own = Vec::new();
    element::add(&mut own, element::VERSION, &[0x34, 1]);
    end.periodic(PERIODIC, &own, 110, 0).unwrap();
    for n in 0..20_u8 {
        end.packet(PEER, &[0x60 | (n % 4); 1400], GUARD).unwrap();
    }
    let given: Vec<_> = std::iter::from_fn(|| end.next_frame(GUARD)).collect();
    assert_eq!(given.len(), MOST_WITH_RADIO);
    end.serve(Served {
        channel: 6,
        slots: Slots::default(),
    });
    for send in given {
        end.sent(send.number, false, 2 * GUARD);
    }
    let mut now = 2 * GUARD;
    while now < ROUND / 2 {
        assert_eq!(end.next_frame(now), None, "{now}");
        events(&mut end, now);
        let wakes = end.wakes_at(now);
        assert!(wakes > now, "{now}");
        now = wakes;
    }
    end.serve(ALL);
    let sent = sends(&mut end, &mut now, ROUND);
    let data = sent.iter().filter(|(_, s)| s.one.is_some());
    assert_eq!(data.count(), 20);
    assert_eq!(end.counts().late + end.counts().unheard, 0);
}

#[test]
fn the_second_packet_of_a_connection_waits_for_the_answer_to_the_first() {
    let known = || {
        let mut end = End::new(ME, ALL, 0);
        end.heard(&peer_says(Slots::ALL, 0, 2), 2, true, None);
        events(&mut end, 2);
        end
    };
    let mut number = 0;
    let mut data = |to, packet: &[u8]| {
        number += 1;
        frame::write_data(to, PEER, number, packet)
    };
    let given = |end: &mut End, now| -> Vec<Vec<u8>> {
        let packet = |e| match e {
            Event::Packet { packet, .. } => Some(packet),
            _ => None,
        };
        events(end, now).into_iter().filter_map(packet).collect()
    };
    let none = Vec::<Vec<u8>>::new();
    let answers = |carries, port: u16| {
        let mut p = packet_of(carries, 0, 100, 0);
        p[42..44].copy_from_slice(&port.to_be_bytes());
        p
    };
    let packets: Vec<_> = (0..5).map(|n| packet_of(UDP, 5_000, 1_200, n)).collect();
    let other = packet_of(UDP, 6_000, 1_200, 0);

    // Three at once: the first alone goes to the guest, and what is of another connection. The rest
    // go once the guest answers this one, in their order, and nothing waits after that.
    let mut end = known();
    for packet in packets.iter().take(3).chain([&other]) {
        end.heard(&data(ME, packet), 1_000, true, None);
    }
    assert_eq!(given(&mut end, 1_010), [packets[0].clone(), other.clone()]);
    end.packet(PEER, &answers(UDP, 7_000), 2_000).unwrap();
    end.packet(PEER, &answers(TCP, 5_000), 2_000).unwrap();
    assert_eq!(given(&mut end, 2_000), none);
    end.packet(PEER, &answers(UDP, 5_000), 3_000).unwrap();
    end.heard(&data(ME, &packets[3]), 3_000, true, None);
    assert_eq!(given(&mut end, 3_000), packets[1..4]);
    // But where it was silent for long.
    end.heard(&peer_says(Slots::ALL, 0, 3), 30_000 + KNOWN_FOR, true, None);
    for packet in &packets[3..] {
        end.heard(&data(ME, packet), 30_000 + KNOWN_FOR, true, None);
    }
    assert_eq!(given(&mut end, 30_000 + KNOWN_FOR), packets[3..4]);

    // A guest that doesn't answer gets them a while later, and its caller is told when.
    let mut end = known();
    for packet in &packets {
        end.heard(&data(ME, packet), 1_000, true, None);
    }
    assert_eq!(given(&mut end, 1_010), packets[..1]);
    let wakes = end.wakes_at(1_010);
    assert!((1_010..=1_000 + ANSWERS).contains(&wakes), "{wakes}");
    assert_eq!(given(&mut end, 999 + ANSWERS), none);
    assert_eq!(given(&mut end, 1_000 + ANSWERS), packets[1..]);

    // The guest's own connection is no new one, nor is a packet for a group, or one of none.
    let mut end = known();
    end.packet(PEER, &answers(UDP, 5_000), 500).unwrap();
    for packet in &packets {
        end.heard(&data(ME, packet), 1_000, true, None);
    }
    assert_eq!(given(&mut end, 1_000), packets);
    let mut end = known();
    let part = packet_of(44, 5_000, 1_200, 0);
    for (to, packet) in [
        (Address::ALL, &packets[0]),
        (Address::ALL, &packets[1]),
        (ME, &part),
        (ME, &part),
    ] {
        end.heard(&data(to, packet), 1_000, true, None);
    }
    assert_eq!(given(&mut end, 1_000).len(), 4);

    // The radio moves, or the link goes: they wait no longer.
    for moves in [true, false] {
        let mut end = known();
        for packet in &packets {
            end.heard(&data(ME, packet), 1_000, true, None);
        }
        if moves {
            let channel = 149;
            end.serve(Served { channel, ..ALL });
        } else {
            end.waits_no_more();
        }
        assert_eq!(given(&mut end, 1_100), packets);
    }

    // Nor where they are more than a first message.
    let mut end = known();
    let many: Vec<_> = (0..20).map(|n| packet_of(UDP, 5_000, 100, n)).collect();
    for (at, packet) in many.iter().enumerate() {
        end.heard(&data(ME, packet), 1_000, true, None);
        let all = if at < MOST_BEHIND { 1 } else { at + 1 };
        assert_eq!(end.events.len(), all, "{at}");
    }
    assert_eq!(given(&mut end, 1_000), many);

    // New connections without end fill no memory.
    let mut end = known();
    for port in 0..1_000 {
        for n in 0..3 {
            let packet = packet_of(TCP, port, 100, n);
            end.heard(&data(ME, &packet), 1_000, true, None);
        }
    }
    assert_eq!((end.known.len(), end.new.len()), (MOST_KNOWN, MOST_KNOWN));
    end.waits_no_more();
    assert_eq!(end.events.len(), MOST_EVENTS);
}
