use super::{CANCEL_REFUSED, INQUIRY_REFUSED, NAMES_MOST, PAIRING_MS, guest_may};
use crate::arbiter::{Arbiter, End, Stack};
use crate::claims::GUEST_INQUIRY;
use crate::hci;
use crate::rig::{
    Rig, answer_r, command, complete, connection_complete, create_connection, drain, event, status,
};
use crate::virt::Caps;
use crate::virt::bredr::Classic;

/// Inquiry, Inquiry Cancel, Periodic Inquiry Mode and Exit Periodic Inquiry Mode.
const INQUIRY: u16 = 0x0401;
const INQUIRY_CANCEL: u16 = 0x0402;
const PERIODIC: u16 = 0x0403;
const EXIT_PERIODIC: u16 = 0x0404;
/// Remote Name Request and its cancel.
const REMOTE_NAME: u16 = 0x0419;
const REMOTE_NAME_CANCEL: u16 = 0x041a;
/// Write Inquiry Mode.
const WRITE_INQUIRY_MODE: u16 = 0x0c45;

/// The general and limited inquiry access codes, as their commands carry them.
const GIAC: [u8; 3] = [0x33, 0x8b, 0x9e];
const LIAC: [u8; 3] = [0x00, 0x8b, 0x9e];

/// A unit of Inquiry_Length: 1.28 s.
const UNIT: u64 = 1280;

/// Peers over BR/EDR.
const PEER: [u8; 6] = [0x21, 0x22, 0x23, 0x24, 0x25, 0x26];
const PEER_2: [u8; 6] = [0x31, 0x32, 0x33, 0x34, 0x35, 0x36];

/// Classes of device: a phone limited-discoverable (bit 13), and one that is not.
const LIMITED_PHONE: [u8; 3] = [0x0c, 0x22, 0x5a];
const PHONE: [u8; 3] = [0x0c, 0x02, 0x5a];

/// An arbiter whose init of R ended, R scripted by the test.
fn raw() -> Arbiter {
    let mut rig = Rig::new(Caps::default());
    rig.settle();
    assert!(rig.a.ready());
    rig.a
}

/// Inquiry's parameters: `lap`, `length` units, at most `most` responses (0: no limit).
fn inquiry(lap: [u8; 3], length: u8, most: u8) -> Vec<u8> {
    let mut p = lap.to_vec();
    p.extend_from_slice(&[length, most]);
    p
}

/// R's Extended Inquiry Result for `peer` of `class`.
fn extended(peer: [u8; 6], class: [u8; 3]) -> Vec<u8> {
    let mut p = vec![1];
    p.extend_from_slice(&peer);
    p.extend_from_slice(&[0x01, 0x00]);
    p.extend_from_slice(&class);
    p.extend_from_slice(&[0x34, 0x12, 0xc4]);
    let mut eir = vec![0u8; 240];
    eir[..3].copy_from_slice(&[0x02, 0x01, 0x06]);
    p.extend(eir);
    event(0x2f, &p)
}

/// [`extended`] as an Inquiry Result with RSSI.
fn with_rssi(peer: [u8; 6], class: [u8; 3]) -> Vec<u8> {
    let mut p = vec![1];
    p.extend_from_slice(&peer);
    p.extend_from_slice(&[0x01, 0x00]);
    p.extend_from_slice(&class);
    p.extend_from_slice(&[0x34, 0x12, 0xc4]);
    event(0x22, &p)
}

/// [`extended`] as an Inquiry Result, its two reserved octets zero.
fn standard(peer: [u8; 6], class: [u8; 3]) -> Vec<u8> {
    let mut p = vec![1];
    p.extend_from_slice(&peer);
    p.extend_from_slice(&[0x01, 0x00, 0x00]);
    p.extend_from_slice(&class);
    p.extend_from_slice(&[0x34, 0x12]);
    event(0x02, &p)
}

/// The H4 bytes of an Inquiry Complete with `status`.
fn inquiry_complete(status: u8) -> Vec<u8> {
    event(0x01, &[status])
}

/// R's Remote Name Request Complete for `peer` with `status` and `name`, zero-padded.
fn name_complete(status: u8, peer: [u8; 6], name: &[u8]) -> Vec<u8> {
    let mut p = vec![status];
    p.extend_from_slice(&peer);
    p.extend_from_slice(name);
    p.resize(255, 0);
    event(0x07, &p)
}

/// Remote Name Request's parameters toward `peer`.
fn name_request(peer: [u8; 6]) -> Vec<u8> {
    let mut p = peer.to_vec();
    p.extend_from_slice(&[0x01, 0x00, 0x00, 0x00]);
    p
}

/// [`raw`] where the host's inquiry of `length` units went to R as it was and R took it.
fn host_inquiring(length: u8) -> Arbiter {
    let mut a = raw();
    let asked = command(INQUIRY, &inquiry(GIAC, length, 0));
    a.input(End::Host, &asked);
    assert_eq!(answer_r(&mut a), vec![asked]);
    assert_eq!(drain(&mut a, End::Host), vec![status(INQUIRY, 0)]);
    a
}

/// The host's inquiry alone goes to R as it is, and R's answer, results and Inquiry Complete
/// reach the host unchanged; the guest hears none of it.
#[test]
fn the_hosts_inquiry_alone_goes_to_r_as_it_is() {
    let mut a = host_inquiring(8);
    for result in [extended(PEER, PHONE), with_rssi(PEER_2, PHONE)] {
        a.input(End::Real, &result);
        assert_eq!(drain(&mut a, End::Host), vec![result]);
    }
    a.input(End::Real, &inquiry_complete(0));
    assert_eq!(drain(&mut a, End::Host), vec![inquiry_complete(0)]);
    assert!(drain(&mut a, End::Guest).is_empty());
    assert!(a.next_packet(End::Real).is_none());
}

/// While the host's inquiry runs on R, the guest's is answered here and R's serves both: each
/// hears R's results, the guest in its own mode, and its Inquiry Complete at its own length.
#[test]
fn one_inquiry_on_r_serves_both_stacks() {
    let mut a = host_inquiring(4);
    let t0 = a.now;
    a.input(End::Guest, &command(INQUIRY, &inquiry(GIAC, 2, 0)));
    assert_eq!(drain(&mut a, End::Guest), vec![status(INQUIRY, 0)]);
    assert!(a.next_packet(End::Real).is_none(), "one inquiry on R");
    a.input(End::Real, &extended(PEER, PHONE));
    assert_eq!(drain(&mut a, End::Host), vec![extended(PEER, PHONE)]);
    assert_eq!(drain(&mut a, End::Guest), vec![standard(PEER, PHONE)]);
    a.at(t0 + 2 * UNIT - 1);
    assert!(drain(&mut a, End::Guest).is_empty());
    a.at(t0 + 2 * UNIT);
    assert_eq!(drain(&mut a, End::Guest), vec![inquiry_complete(0)]);
    assert!(drain(&mut a, End::Host).is_empty());
    a.input(End::Real, &extended(PEER_2, PHONE));
    assert!(drain(&mut a, End::Guest).is_empty(), "its inquiry ended");
    a.input(End::Real, &inquiry_complete(0));
    assert_eq!(
        drain(&mut a, End::Host),
        vec![extended(PEER_2, PHONE), inquiry_complete(0)]
    );
    assert!(drain(&mut a, End::Guest).is_empty());
    assert!(a.next_packet(End::Real).is_none());
}

/// A stack that searches while the other's search runs hears of the devices R told of before, as R
/// tells of each once a search: the headset, already found by the host, is in the guest's list at
/// once, and neither stack hears of it twice.
#[test]
fn a_stack_that_joins_an_inquiry_hears_what_r_told_before() {
    let mut rig = Rig::new(Caps::default());
    let mut headset = Classic::sink(PEER);
    headset.pairing_mode();
    rig.r.air.classic = vec![headset];
    rig.settle();
    let found = |rig: &mut Rig, stack| -> Vec<[u8; 6]> {
        let results = rig.events(stack).into_iter();
        let results = results.filter(|e| matches!(e.code, 0x02 | 0x22 | 0x2f));
        results.map(|e| hci::peer_at(&e.params, 1)).collect()
    };
    assert_eq!(rig.host(INQUIRY, &inquiry(GIAC, 8, 0)), [0]);
    rig.tick();
    assert_eq!(found(&mut rig, Stack::Host), [PEER]);
    assert_eq!(rig.send(Stack::Guest, INQUIRY, &inquiry(GIAC, 8, 0)), [0]);
    assert_eq!(found(&mut rig, Stack::Guest), [PEER]);
    rig.tick();
    assert!(found(&mut rig, Stack::Guest).is_empty());
    assert!(found(&mut rig, Stack::Host).is_empty());
}

/// What a stack hears as it joins counts to its Num_Responses, and ends its inquiry there; the
/// other's goes on. An inquiry R runs anew tells of everything itself.
#[test]
fn what_a_stack_hears_as_it_joins_counts_as_its_responses() {
    let mut a = host_inquiring(4);
    a.input(End::Real, &extended(PEER, PHONE));
    a.input(End::Real, &extended(PEER, LIMITED_PHONE));
    a.input(End::Real, &extended(PEER_2, PHONE));
    assert_eq!(drain(&mut a, End::Host).len(), 3);
    a.input(End::Guest, &command(INQUIRY, &inquiry(GIAC, 4, 1)));
    let heard = [
        status(INQUIRY, 0),
        standard(PEER, LIMITED_PHONE),
        inquiry_complete(0),
    ];
    assert_eq!(drain(&mut a, End::Guest), heard);
    assert!(drain(&mut a, End::Host).is_empty());
    a.input(End::Real, &inquiry_complete(0));
    assert_eq!(drain(&mut a, End::Host), [inquiry_complete(0)]);
    let asked = command(INQUIRY, &inquiry(GIAC, 4, 0));
    a.input(End::Host, &asked);
    assert_eq!(answer_r(&mut a), [asked]);
    a.input(End::Guest, &command(INQUIRY, &inquiry(GIAC, 4, 0)));
    assert_eq!(drain(&mut a, End::Guest), [status(INQUIRY, 0)]);
}

/// The guest hears each result in the form its inquiry mode takes: standard where it wrote
/// none, with RSSI in mode 1, as R gives it in mode 2; the host hears R's.
#[test]
fn each_stack_hears_results_in_its_own_mode() {
    let mut a = host_inquiring(8);
    a.input(End::Guest, &command(INQUIRY, &inquiry(GIAC, 8, 0)));
    drain(&mut a, End::Guest);
    for (mode, want) in [
        (None, standard(PEER, PHONE)),
        (Some(1), with_rssi(PEER, PHONE)),
        (Some(2), extended(PEER, PHONE)),
    ] {
        if let Some(mode) = mode {
            a.input(End::Guest, &command(WRITE_INQUIRY_MODE, &[mode]));
            assert_eq!(
                drain(&mut a, End::Guest),
                vec![complete(WRITE_INQUIRY_MODE, &[0])]
            );
        }
        a.input(End::Real, &extended(PEER, PHONE));
        assert_eq!(drain(&mut a, End::Host), vec![extended(PEER, PHONE)]);
        assert_eq!(drain(&mut a, End::Guest), vec![want], "{mode:?}");
    }
    a.input(End::Real, &with_rssi(PEER_2, PHONE));
    assert_eq!(drain(&mut a, End::Guest), vec![with_rssi(PEER_2, PHONE)]);
    assert!(
        a.next_packet(End::Real).is_none(),
        "the guest's mode never reaches R"
    );
}

/// While R inquires with GIAC, a stack that asked only for LIAC hears only the results of
/// limited-discoverable devices.
#[test]
fn a_liac_stack_hears_only_limited_discoverable_devices() {
    let mut a = host_inquiring(8);
    a.input(End::Guest, &command(INQUIRY, &inquiry(LIAC, 8, 0)));
    assert_eq!(drain(&mut a, End::Guest), vec![status(INQUIRY, 0)]);
    assert!(a.next_packet(End::Real).is_none(), "R's GIAC covers it");
    a.input(End::Real, &extended(PEER, PHONE));
    a.input(End::Real, &extended(PEER_2, LIMITED_PHONE));
    assert_eq!(drain(&mut a, End::Host).len(), 2);
    assert_eq!(
        drain(&mut a, End::Guest),
        vec![standard(PEER_2, LIMITED_PHONE)]
    );
}

/// A stack whose inquiry has its Num_Responses hears its Inquiry Complete at once, and no more
/// results; R's inquiry goes on for the other stack.
#[test]
fn a_stack_ends_at_its_number_of_responses() {
    let mut a = host_inquiring(8);
    a.input(End::Guest, &command(INQUIRY, &inquiry(GIAC, 8, 1)));
    drain(&mut a, End::Guest);
    a.input(End::Real, &extended(PEER, PHONE));
    assert_eq!(
        drain(&mut a, End::Guest),
        vec![standard(PEER, PHONE), inquiry_complete(0)]
    );
    a.input(End::Real, &extended(PEER_2, PHONE));
    assert!(drain(&mut a, End::Guest).is_empty());
    assert_eq!(drain(&mut a, End::Host).len(), 2);
    assert!(a.next_packet(End::Real).is_none());
}

/// Where R runs the guest's LIAC inquiry and the host asks for GIAC, R's inquiry is cancelled
/// and runs again with GIAC for the longer time left, and each stack's ends here at its time;
/// once none lasts, R's is cancelled. R's Inquiry Complete that crosses the cancel, and R's
/// refusal of a cancel that came after its inquiry ended, reach neither stack.
#[test]
fn a_narrower_inquiry_on_r_runs_again_for_both() {
    let mut a = raw();
    let t0 = a.now;
    let guests = command(INQUIRY, &inquiry(LIAC, 4, 0));
    a.input(End::Guest, &guests);
    assert_eq!(answer_r(&mut a), vec![guests]);
    assert_eq!(drain(&mut a, End::Guest), vec![status(INQUIRY, 0)]);
    a.input(End::Host, &command(INQUIRY, &inquiry(GIAC, 2, 0)));
    assert_eq!(drain(&mut a, End::Host), vec![status(INQUIRY, 0)]);
    assert_eq!(
        answer_r(&mut a),
        vec![
            command(INQUIRY_CANCEL, &[]),
            command(INQUIRY, &inquiry(GIAC, 4, 0))
        ]
    );
    a.at(t0 + 2 * UNIT);
    assert_eq!(drain(&mut a, End::Host), vec![inquiry_complete(0)]);
    assert!(a.next_packet(End::Real).is_none(), "the guest's lasts");
    a.at(t0 + 4 * UNIT);
    assert_eq!(drain(&mut a, End::Guest), vec![inquiry_complete(0)]);
    assert_eq!(a.next_packet(End::Real), Some(command(INQUIRY_CANCEL, &[])));
    a.input(End::Real, &inquiry_complete(0));
    a.input(
        End::Real,
        &complete(INQUIRY_CANCEL, &[hci::COMMAND_DISALLOWED]),
    );
    assert_eq!(a.count(CANCEL_REFUSED), 1);
    assert!(drain(&mut a, End::Host).is_empty(), "no one's");
    assert!(drain(&mut a, End::Guest).is_empty());
    assert!(a.next_packet(End::Real).is_none());
}

/// One stack's Inquiry Cancel is answered here while the other's inquiry runs, and ends its
/// own unheard; the last one's goes to R.
#[test]
fn one_stacks_cancel_is_answered_here_while_the_others_runs() {
    let mut a = host_inquiring(8);
    a.input(End::Guest, &command(INQUIRY, &inquiry(GIAC, 8, 0)));
    drain(&mut a, End::Guest);
    a.input(End::Guest, &command(INQUIRY_CANCEL, &[]));
    assert_eq!(
        drain(&mut a, End::Guest),
        vec![complete(INQUIRY_CANCEL, &[0])]
    );
    assert!(a.next_packet(End::Real).is_none());
    a.input(End::Real, &extended(PEER, PHONE));
    assert!(drain(&mut a, End::Guest).is_empty(), "its inquiry ended");
    drain(&mut a, End::Host);
    let cancel = command(INQUIRY_CANCEL, &[]);
    a.input(End::Host, &cancel);
    assert_eq!(answer_r(&mut a), vec![cancel]);
    assert_eq!(
        drain(&mut a, End::Host),
        vec![complete(INQUIRY_CANCEL, &[0])]
    );
}

/// A stack's second inquiry while its first lasts is refused with Command Disallowed, and one
/// with an Inquiry_Length out of range or a code that is no inquiry access code with Invalid
/// HCI Command Parameters, none reaching R.
#[test]
fn a_second_inquiry_and_an_invalid_one_are_refused() {
    let mut a = host_inquiring(8);
    a.input(End::Host, &command(INQUIRY, &inquiry(GIAC, 8, 0)));
    assert_eq!(
        drain(&mut a, End::Host),
        vec![status(INQUIRY, hci::COMMAND_DISALLOWED)]
    );
    for params in [
        inquiry(GIAC, 0, 0),
        inquiry(GIAC, 0x31, 0),
        inquiry([0x40, 0x8b, 0x9e], 4, 0),
    ] {
        a.input(End::Guest, &command(INQUIRY, &params));
        assert_eq!(
            drain(&mut a, End::Guest),
            vec![status(INQUIRY, hci::INVALID_PARAMETERS)],
            "{params:02x?}"
        );
    }
    assert!(a.next_packet(End::Real).is_none());
}

/// Ahead of a classic create, R's inquiry is cancelled, and after the create's link completes
/// it runs again as the arbiter's own for the time left; the host's inquiry ends here at its
/// time, and no stack hears of the pause.
#[test]
fn a_create_pauses_rs_inquiry_and_it_runs_again_after() {
    let mut a = host_inquiring(8);
    let t0 = a.now;
    let create = command(0x0405, &create_connection(PEER));
    a.input(End::Guest, &create);
    assert_eq!(drain(&mut a, End::Guest), vec![status(0x0405, 0)]);
    assert_eq!(answer_r(&mut a), vec![command(INQUIRY_CANCEL, &[]), create]);
    assert!(drain(&mut a, End::Host).is_empty(), "the host is not told");
    a.at(t0 + UNIT);
    assert!(
        a.next_packet(End::Real).is_none(),
        "paused while the create runs"
    );
    // Page Timeout.
    let failed = connection_complete(0x04, 0, PEER);
    a.input(End::Real, &failed);
    assert_eq!(drain(&mut a, End::Guest), vec![failed]);
    assert_eq!(
        answer_r(&mut a),
        vec![command(INQUIRY, &inquiry(GIAC, 7, 0))]
    );
    a.at(t0 + 8 * UNIT);
    assert_eq!(drain(&mut a, End::Host), vec![inquiry_complete(0)]);
    assert_eq!(a.count(INQUIRY_REFUSED), 0);
}

/// The host's search waits from the guest's create until its pairing ended, one the host starts
/// meanwhile too: the adapter does not search while a guest pairs a headset, and searches again
/// after, the host told nothing of it.
#[test]
fn a_search_waits_until_the_guests_pairing_ended() {
    let mut rig = Rig::new(Caps::default());
    let mut headset = Classic::sink(PEER);
    headset.pairing_mode();
    rig.r.air.classic = vec![headset];
    rig.settle();
    assert_eq!(rig.send(Stack::Guest, 0x0c56, &[1]), [0]);
    let create = create_connection(PEER);
    assert_eq!(rig.send(Stack::Guest, 0x0405, &create), [0]);
    assert_eq!(rig.host(INQUIRY, &inquiry(GIAC, 8, 0)), [0]);
    assert!(!rig.r.inquires(), "the create runs");
    let heard = |rig: &mut Rig| -> Vec<u8> {
        rig.tick();
        rig.events(Stack::Guest).iter().map(|e| e.code).collect()
    };
    assert_eq!(heard(&mut rig), [hci::CONNECTION_COMPLETE]);
    let [lo, hi] = rig.r.classic_link(PEER).unwrap().to_le_bytes();
    let peer_and = |more: &[u8]| [&PEER[..], more].concat();
    let steps = [
        (0x0411, vec![lo, hi], hci::LINK_KEY_REQUEST),
        (0x040c, peer_and(&[]), hci::IO_CAPABILITY_REQUEST),
        (0x042b, peer_and(&[1, 0, 3]), hci::USER_CONFIRMATION_REQUEST),
        (0x042c, peer_and(&[]), hci::AUTHENTICATION_COMPLETE),
    ];
    for (opcode, params, brings) in steps {
        assert!(!rig.r.inquires(), "before {opcode:#06x}");
        assert_eq!(rig.send(Stack::Guest, opcode, &params)[0], 0);
        assert_eq!(heard(&mut rig).last(), Some(&brings), "{opcode:#06x}");
    }
    assert!(rig.r.inquires(), "the pairing ended");
    assert!(rig.events(Stack::Host).is_empty());
    rig.tick();
    let found = rig.events(Stack::Host);
    assert_eq!(hci::peer_at(&found[0].params, 1), PEER);
}

/// While the guest's new link is not authenticated, no inquiry runs on R, so its next create has
/// none to cancel; once it is and one runs, the next create cancels it first.
#[test]
fn a_create_cancels_an_inquiry_where_one_runs() {
    let mut a = raw();
    let toward = |peer| command(0x0405, &create_connection(peer));
    let searches = command(INQUIRY, &inquiry(GIAC, 8, 0));
    a.input(End::Guest, &toward(PEER));
    answer_r(&mut a);
    a.input(End::Real, &connection_complete(0, 0x0041, PEER));
    a.input(End::Guest, &searches);
    assert!(a.next_packet(End::Real).is_none(), "the guest may pair");
    a.input(End::Guest, &toward(PEER_2));
    assert_eq!(answer_r(&mut a), [toward(PEER_2)]);
    // Page Timeout; the first link still holds the inquiry back.
    a.input(End::Real, &connection_complete(0x04, 0, PEER_2));
    assert!(a.next_packet(End::Real).is_none());
    let paired = event(hci::AUTHENTICATION_COMPLETE, &[0, 0x41, 0]);
    a.input(End::Real, &paired);
    assert_eq!(answer_r(&mut a), [searches]);
    a.input(End::Guest, &toward(PEER_2));
    let cancel = command(INQUIRY_CANCEL, &[]);
    assert_eq!(answer_r(&mut a), [cancel, toward(PEER_2)]);
}

/// The guest's link holds the host's search back no longer than its pairing may take: it goes on
/// where the link ends, and at the latest once the time for a pairing is over.
#[test]
fn a_pairing_that_never_ends_holds_no_search_for_good() {
    for ends in [true, false] {
        let mut a = host_inquiring(48);
        let t0 = a.now;
        let create = command(0x0405, &create_connection(PEER));
        a.input(End::Guest, &create);
        assert_eq!(answer_r(&mut a), [command(INQUIRY_CANCEL, &[]), create]);
        a.input(End::Real, &connection_complete(0, 0x0041, PEER));
        a.at(t0 + PAIRING_MS - 1);
        assert!(a.next_packet(End::Real).is_none(), "the guest may pair");
        if ends {
            a.input(
                End::Real,
                &event(hci::DISCONNECTION_COMPLETE, &[0, 0x41, 0, 0x13]),
            );
        } else {
            assert_eq!(a.deadline(), Some(t0 + PAIRING_MS));
            a.at(t0 + PAIRING_MS);
        }
        // 61.44 s less 30 s, in whole units.
        let left = command(INQUIRY, &inquiry(GIAC, 25, 0));
        assert_eq!(answer_r(&mut a), [left]);
        assert_eq!(drain(&mut a, End::Host), Vec::<Vec<u8>>::new());
    }
}

/// Periodic Inquiry Mode is answered here and carried as timed inquiries, one each
/// Min_Period_Length, each with its Inquiry Complete; Exit Periodic Inquiry Mode ends them. Its
/// periods must exceed its length.
#[test]
fn periodic_inquiry_is_carried_as_timed_inquiries() {
    let mut a = raw();
    let t0 = a.now;
    let mut bad = vec![0x10, 0x00, 0x02, 0x00];
    bad.extend(inquiry(GIAC, 2, 0));
    a.input(End::Guest, &command(PERIODIC, &bad));
    assert_eq!(
        drain(&mut a, End::Guest),
        vec![complete(PERIODIC, &[hci::INVALID_PARAMETERS])]
    );
    let mut params = vec![0x10, 0x00, 0x08, 0x00];
    params.extend(inquiry(GIAC, 2, 0));
    a.input(End::Guest, &command(PERIODIC, &params));
    assert_eq!(drain(&mut a, End::Guest), vec![complete(PERIODIC, &[0])]);
    assert_eq!(
        answer_r(&mut a),
        vec![command(INQUIRY, &inquiry(GIAC, 2, 0))]
    );
    a.input(End::Real, &extended(PEER, PHONE));
    a.at(t0 + 2 * UNIT);
    assert_eq!(
        drain(&mut a, End::Guest),
        vec![standard(PEER, PHONE), inquiry_complete(0)]
    );
    assert_eq!(answer_r(&mut a), vec![command(INQUIRY_CANCEL, &[])]);
    a.at(t0 + 8 * UNIT);
    assert_eq!(
        answer_r(&mut a),
        vec![command(INQUIRY, &inquiry(GIAC, 2, 0))]
    );
    a.input(End::Guest, &command(EXIT_PERIODIC, &[]));
    assert_eq!(
        drain(&mut a, End::Guest),
        vec![complete(EXIT_PERIODIC, &[0])]
    );
    assert_eq!(answer_r(&mut a), vec![command(INQUIRY_CANCEL, &[])]);
    a.at(t0 + 16 * UNIT);
    assert!(a.next_packet(End::Real).is_none());
    assert!(drain(&mut a, End::Guest).is_empty());
}

/// A peer's name is asked of R once: the second stack to ask is answered here, and R's
/// completion, with the remote host's features before it, goes to both.
#[test]
fn a_remote_name_goes_to_r_once_and_its_completion_to_each_asker() {
    let mut a = raw();
    let asked = command(REMOTE_NAME, &name_request(PEER));
    a.input(End::Host, &asked);
    assert_eq!(answer_r(&mut a), vec![asked]);
    assert_eq!(drain(&mut a, End::Host), vec![status(REMOTE_NAME, 0)]);
    a.input(End::Guest, &command(REMOTE_NAME, &name_request(PEER)));
    assert_eq!(drain(&mut a, End::Guest), vec![status(REMOTE_NAME, 0)]);
    assert!(a.next_packet(End::Real).is_none());
    let mut features = PEER.to_vec();
    features.extend_from_slice(&[0x0f, 0, 0, 0, 0, 0, 0, 0]);
    let features = event(hci::REMOTE_HOST_FEATURES, &features);
    let done = name_complete(0, PEER, b"Phone");
    a.input(End::Real, &features);
    a.input(End::Real, &done);
    for end in [End::Host, End::Guest] {
        assert_eq!(drain(&mut a, end), vec![features.clone(), done.clone()]);
    }
    a.input(End::Real, &done);
    assert!(drain(&mut a, End::Guest).is_empty(), "its request ended");
}

/// One stack's Remote Name Request Cancel while the other waits for the same name is answered
/// here, and its request ends with Unknown Connection Identifier; R's completion goes to the
/// other stack alone.
#[test]
fn a_name_cancel_is_answered_here_while_another_stack_waits() {
    let mut a = raw();
    a.input(End::Guest, &command(REMOTE_NAME, &name_request(PEER)));
    answer_r(&mut a);
    drain(&mut a, End::Guest);
    a.input(End::Host, &command(REMOTE_NAME, &name_request(PEER)));
    drain(&mut a, End::Host);
    a.input(End::Host, &command(REMOTE_NAME_CANCEL, &PEER));
    let mut returns = vec![0];
    returns.extend_from_slice(&PEER);
    assert_eq!(
        drain(&mut a, End::Host),
        vec![
            complete(REMOTE_NAME_CANCEL, &returns),
            name_complete(hci::UNKNOWN_CONNECTION, PEER, &[])
        ]
    );
    assert!(a.next_packet(End::Real).is_none());
    let done = name_complete(0, PEER, b"Phone");
    a.input(End::Real, &done);
    assert_eq!(drain(&mut a, End::Guest), vec![done]);
    assert!(drain(&mut a, End::Host).is_empty());
}

/// Past the names kept, a stack's name request is refused with Command Disallowed.
#[test]
fn name_requests_past_the_ones_kept_are_refused() {
    let mut a = raw();
    for n in 0..NAMES_MOST {
        let mut peer = PEER;
        peer[0] = u8::try_from(n).unwrap();
        a.input(End::Host, &command(REMOTE_NAME, &name_request(peer)));
        answer_r(&mut a);
    }
    drain(&mut a, End::Host);
    a.input(End::Host, &command(REMOTE_NAME, &name_request(PEER_2)));
    assert_eq!(
        drain(&mut a, End::Host),
        vec![status(REMOTE_NAME, hci::COMMAND_DISALLOWED)]
    );
    assert!(a.next_packet(End::Real).is_none());
}

/// The guest's Reset ends its inquiry unheard, and R's, which ran for the guest alone, is
/// cancelled; R's results meanwhile reach neither stack, and the guest hears only its Reset's
/// end.
#[test]
fn the_guests_reset_ends_its_inquiry_and_rs() {
    let mut a = raw();
    let guests = command(INQUIRY, &inquiry(GIAC, 8, 0));
    a.input(End::Guest, &guests);
    assert_eq!(answer_r(&mut a), vec![guests]);
    drain(&mut a, End::Guest);
    a.input(End::Guest, &command(hci::RESET, &[]));
    a.input(End::Real, &extended(PEER, PHONE));
    assert_eq!(answer_r(&mut a), vec![command(INQUIRY_CANCEL, &[])]);
    assert_eq!(drain(&mut a, End::Guest), vec![complete(hci::RESET, &[0])]);
    assert!(drain(&mut a, End::Host).is_empty());
}

/// The host's Reset while the guest's inquiry runs on R with the host's: the host's own Inquiry
/// Cancel, which its Reset sends, never reaches R, and the guest's inquiry goes on.
#[test]
fn the_hosts_reset_leaves_the_guests_inquiry_running() {
    let mut a = host_inquiring(8);
    a.input(End::Guest, &command(INQUIRY, &inquiry(GIAC, 8, 0)));
    drain(&mut a, End::Guest);
    a.input(End::Host, &command(hci::RESET, &[]));
    let sent = answer_r(&mut a);
    assert!(!sent.contains(&command(INQUIRY_CANCEL, &[])), "{sent:02x?}");
    // Its Reset's end, whatever the arbiter tells the host after it.
    assert_eq!(
        drain(&mut a, End::Host).first(),
        Some(&complete(hci::RESET, &[0]))
    );
    a.input(End::Real, &extended(PEER, PHONE));
    assert_eq!(drain(&mut a, End::Guest), vec![standard(PEER, PHONE)]);
    assert!(drain(&mut a, End::Host).is_empty());
}

/// The guest's commands the module carries are the ones its claims name.
#[test]
fn the_guests_commands_are_the_ones_its_claims_name() {
    for op in 0x0400_u16..=0x0fff {
        assert_eq!(GUEST_INQUIRY.contains(&op), guest_may(op), "{op:#06x}");
    }
}

/// The guest's Remote Name Request Cancel toward a peer no stack has a link to, whose name it
/// alone waits for, goes to R: R's answer, and R's completion of the request, go to the guest.
#[test]
fn the_guests_name_cancel_toward_a_peer_of_no_link_goes_to_r() {
    let mut a = raw();
    a.input(End::Guest, &command(REMOTE_NAME, &name_request(PEER)));
    answer_r(&mut a);
    drain(&mut a, End::Guest);
    let cancel = command(REMOTE_NAME_CANCEL, &PEER);
    a.input(End::Guest, &cancel);
    assert_eq!(answer_r(&mut a), vec![cancel]);
    let ended = name_complete(hci::UNKNOWN_CONNECTION, PEER, &[]);
    a.input(End::Real, &ended);
    assert_eq!(
        drain(&mut a, End::Guest),
        vec![complete(REMOTE_NAME_CANCEL, &[0]), ended]
    );
    assert!(drain(&mut a, End::Host).is_empty());
}
