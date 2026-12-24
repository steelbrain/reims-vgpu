use super::{
    GUEST_CREATE_TO_HOSTS, GUEST_NAMES_HOSTS, GUEST_NAMES_NONE, HOST_CREATE_TO_GUESTS,
    HOST_NAMES_GUESTS, MAX_OFFERS, OFFERS_FULL, PEERS_FULL,
};
use crate::arbiter::{Arbiter, Config, End, PREEMPTED, Stack};
use crate::hci;
use crate::rig::{
    Rig, about, answer_r, command, connection_complete, connection_request, create_connection,
    drain, event, naming, opcodes, status,
};
use crate::virt::Caps;

/// How long the host's create waits behind the guest's.
const PREEMPT_MS: u64 = crate::arbiter::PREEMPT_MS;

/// Peers over BR/EDR.
const HEADSET: [u8; 6] = [0x11, 0x12, 0x13, 0x14, 0x15, 0x16];
const SPEAKER: [u8; 6] = [0x21, 0x22, 0x23, 0x24, 0x25, 0x26];
const KEYBOARD: [u8; 6] = [0x31, 0x32, 0x33, 0x34, 0x35, 0x36];

/// The arbiter made with `config`, its init of R ended, R scripted by the test.
fn raw_with(config: Config) -> Arbiter {
    let mut rig = Rig::with(config, Caps::default());
    rig.settle();
    assert!(rig.a.ready());
    rig.a
}

/// [`raw_with`] the default configuration.
fn raw() -> Arbiter {
    raw_with(Config::default())
}

/// [`raw`] where the guest's create made its link to `peer` on `handle`, every answer taken.
fn guest_linked(peer: [u8; 6], handle: u16) -> Arbiter {
    let mut a = raw();
    a.input(End::Guest, &command(0x0405, &create_connection(peer)));
    answer_r(&mut a);
    a.input(End::Real, &connection_complete(0, handle, peer));
    drain(&mut a, End::Guest);
    a
}

/// The guest's Create Connection is answered at once and reaches R, and R's Connection Complete
/// gives the guest the link: the guest hears it and the host does not, and the link's handle is
/// the guest's to name, so the host's Disconnect of it never reaches R while the guest's does.
#[test]
fn a_guests_classic_create_gives_it_the_handle() {
    let mut a = raw();
    let create = command(0x0405, &create_connection(HEADSET));
    a.input(End::Guest, &create);
    assert_eq!(drain(&mut a, End::Guest), vec![status(0x0405, 0)]);
    assert_eq!(answer_r(&mut a), vec![create]);
    let done = connection_complete(0, 0x0041, HEADSET);
    a.input(End::Real, &done);
    assert_eq!(drain(&mut a, End::Guest), vec![done]);
    assert!(drain(&mut a, End::Host).is_empty());
    assert_eq!(a.owners.given(0x0041), Some(Stack::Guest));
    let disconnect = command(0x0406, &[0x41, 0x00, 0x13]);
    a.input(End::Host, &disconnect);
    assert!(a.next_packet(End::Real).is_none());
    assert_eq!(drain(&mut a, End::Host), vec![status(0x0406, 0x02)]);
    a.input(End::Guest, &disconnect);
    assert_eq!(answer_r(&mut a), vec![disconnect]);
}

/// A command on a classic link's handle reaches R only from the link's owner: the host's Sniff
/// Mode on the guest's link, and the guest's on the host's, are answered Unknown Connection
/// Identifier and never reach R; each on its own link reaches R. R's Mode Change for a link goes
/// to the link's owner alone.
#[test]
fn a_command_on_a_classic_handle_not_its_own_is_refused() {
    let mut a = guest_linked(HEADSET, 0x0041);
    a.input(End::Real, &connection_complete(0, 0x0040, SPEAKER));
    assert_eq!(
        drain(&mut a, End::Host).len(),
        1,
        "a link no create made is the host's"
    );
    let sniff = |h: u16| {
        let [lo, hi] = h.to_le_bytes();
        command(0x0803, &[lo, hi, 0x20, 0, 0x10, 0, 4, 0, 1, 0])
    };
    a.input(End::Host, &sniff(0x0041));
    a.input(End::Guest, &sniff(0x0040));
    assert!(a.next_packet(End::Real).is_none());
    assert_eq!(drain(&mut a, End::Host), vec![status(0x0803, 0x02)]);
    assert_eq!(drain(&mut a, End::Guest), vec![status(0x0803, 0x02)]);
    assert_eq!(
        a.count("a command from H on a handle not its own, refused"),
        1
    );
    assert_eq!(
        a.count("a command from G on a handle not its own, refused"),
        1
    );
    a.input(End::Guest, &sniff(0x0041));
    a.input(End::Host, &sniff(0x0040));
    assert_eq!(answer_r(&mut a), vec![sniff(0x0041), sniff(0x0040)]);
    drain(&mut a, End::Host);
    drain(&mut a, End::Guest);
    let mode = |h: u16| {
        let [lo, hi] = h.to_le_bytes();
        event(hci::MODE_CHANGE, &[0, lo, hi, 0x02, 0x20, 0])
    };
    a.input(End::Real, &mode(0x0041));
    a.input(End::Real, &mode(0x0040));
    assert_eq!(drain(&mut a, End::Guest), vec![mode(0x0041)]);
    assert_eq!(drain(&mut a, End::Host), vec![mode(0x0040)]);
}

/// A create toward a peer the other stack has a link or a pending create to is answered ACL
/// Connection Already Exists and never reaches R: the host's toward the guest's headset, and
/// the guest's toward the speaker the host pages.
#[test]
fn a_second_create_to_a_linked_peer_is_answered_already_exists() {
    let mut a = guest_linked(HEADSET, 0x0041);
    a.input(End::Host, &command(0x0405, &create_connection(HEADSET)));
    assert!(a.next_packet(End::Real).is_none());
    assert_eq!(
        drain(&mut a, End::Host),
        vec![status(0x0405, hci::ACL_EXISTS)]
    );
    a.input(End::Host, &command(0x0405, &create_connection(SPEAKER)));
    assert_eq!(opcodes(&answer_r(&mut a)), vec![0x0405]);
    assert_eq!(drain(&mut a, End::Host), vec![status(0x0405, 0)]);
    a.input(End::Guest, &command(0x0405, &create_connection(SPEAKER)));
    assert!(a.next_packet(End::Real).is_none());
    assert_eq!(
        drain(&mut a, End::Guest),
        vec![status(0x0405, hci::ACL_EXISTS)]
    );
    assert_eq!(a.count(HOST_CREATE_TO_GUESTS), 1);
    assert_eq!(a.count(GUEST_CREATE_TO_HOSTS), 1);
}

/// R has one classic create at a time, the host's first: the host's create waits behind the
/// guest's page for PREEMPT_MS at most, then the arbiter cancels the guest's page, whose failed
/// completion goes to no stack, makes the host's, and makes the guest's again once the host's
/// completes. The guest hears its Command Status and its link alone.
#[test]
fn the_hosts_create_preempts_the_guests_page_after_preempt_ms() {
    let mut a = raw();
    let toward_headset = command(0x0405, &create_connection(HEADSET));
    a.input(End::Guest, &toward_headset);
    assert_eq!(answer_r(&mut a), vec![toward_headset.clone()]);
    a.at(10);
    let toward_speaker = command(0x0405, &create_connection(SPEAKER));
    a.input(End::Host, &toward_speaker);
    assert_eq!(
        drain(&mut a, End::Host),
        vec![status(0x0405, 0)],
        "answered at once"
    );
    assert!(
        a.next_packet(End::Real).is_none(),
        "it waits behind the guest's"
    );
    assert_eq!(a.deadline(), Some(10 + PREEMPT_MS));
    a.at(10 + PREEMPT_MS - 1);
    assert!(a.next_packet(End::Real).is_none());
    a.at(10 + PREEMPT_MS);
    assert_eq!(answer_r(&mut a), vec![command(0x0408, &HEADSET)]);
    a.input(End::Real, &connection_complete(0x02, 0, HEADSET));
    assert_eq!(answer_r(&mut a), vec![toward_speaker]);
    let host_link = connection_complete(0, 0x0040, SPEAKER);
    a.input(End::Real, &host_link);
    assert_eq!(drain(&mut a, End::Host), vec![host_link]);
    assert_eq!(
        answer_r(&mut a),
        vec![toward_headset],
        "the guest's, made again"
    );
    let guest_link = connection_complete(0, 0x0041, HEADSET);
    a.input(End::Real, &guest_link);
    assert_eq!(
        drain(&mut a, End::Guest),
        vec![status(0x0405, 0), guest_link]
    );
    assert_eq!(a.count(PREEMPTED), 1);
}

/// A stack's Create Connection Cancel of its create still waiting for R ends it here, as R
/// would: a Command Complete, then a failed Connection Complete (Unknown Connection Identifier),
/// and R never sees the create. The guest's cancel naming a peer it has no create or link to is
/// refused.
#[test]
fn a_cancel_of_a_waiting_classic_create_ends_it_here() {
    let mut a = raw();
    a.input(End::Host, &command(0x0405, &create_connection(SPEAKER)));
    assert_eq!(opcodes(&answer_r(&mut a)), vec![0x0405]);
    a.input(End::Guest, &command(0x0405, &create_connection(HEADSET)));
    assert!(
        a.next_packet(End::Real).is_none(),
        "it waits behind the host's"
    );
    a.input(End::Guest, &command(0x0408, &KEYBOARD));
    a.input(End::Guest, &command(0x0408, &HEADSET));
    assert!(a.next_packet(End::Real).is_none());
    let mut unknown = vec![0x02];
    unknown.extend_from_slice(&KEYBOARD);
    let mut cancelled = vec![0];
    cancelled.extend_from_slice(&HEADSET);
    let heard = vec![
        status(0x0405, 0),
        hci::command_complete(0x0408, &unknown),
        hci::command_complete(0x0408, &cancelled),
        connection_complete(0x02, 0, HEADSET),
    ];
    assert_eq!(drain(&mut a, End::Guest), heard);
    assert_eq!(a.count(GUEST_NAMES_NONE), 1);
    a.input(End::Real, &connection_complete(0, 0x0040, SPEAKER));
    assert!(
        a.next_packet(End::Real).is_none(),
        "the guest's create is gone"
    );
}

/// The guest's Reset cancels its create on R, as the host's does its own: the cancel's failed
/// completion goes to neither stack, and the host's create toward that peer then reaches R.
#[test]
fn a_guests_reset_cancels_its_classic_create_for_neither_stack() {
    let mut a = raw();
    a.input(End::Guest, &command(0x0405, &create_connection(HEADSET)));
    answer_r(&mut a);
    drain(&mut a, End::Guest);
    a.input(End::Guest, &command(hci::RESET, &[]));
    assert_eq!(answer_r(&mut a), vec![command(0x0408, &HEADSET)]);
    let reset_done = event(hci::COMMAND_COMPLETE, &[1, 0x03, 0x0c, 0]);
    assert_eq!(drain(&mut a, End::Guest), vec![reset_done]);
    a.input(End::Real, &connection_complete(0x02, 0, HEADSET));
    assert!(drain(&mut a, End::Guest).is_empty());
    assert!(drain(&mut a, End::Host).is_empty());
    a.input(End::Host, &command(0x0405, &create_connection(HEADSET)));
    assert_eq!(opcodes(&answer_r(&mut a)), vec![0x0405]);
}

/// The peers table is bounded by the owners table's size: with it full of the host's links, the
/// guest's create is refused with Command Disallowed and counted, and never reaches R.
#[test]
fn a_classic_create_past_the_peers_table_is_refused() {
    let mut a = raw_with(Config {
        owners: 2,
        ..Config::default()
    });
    a.input(End::Real, &connection_complete(0, 0x0040, SPEAKER));
    a.input(End::Real, &connection_complete(0, 0x0042, KEYBOARD));
    assert_eq!(drain(&mut a, End::Host).len(), 2);
    a.input(End::Guest, &command(0x0405, &create_connection(HEADSET)));
    assert!(a.next_packet(End::Real).is_none());
    let refused = status(0x0405, hci::COMMAND_DISALLOWED);
    assert_eq!(drain(&mut a, End::Guest), vec![refused]);
    assert_eq!(a.count(PEERS_FULL), 1);
    assert_eq!(a.classic.peers.len(), 2);
}

/// Who sends a packet of a pairing case.
#[derive(Clone, Copy, Debug)]
enum By {
    /// R, an event.
    R,
    /// The link's owner, a command.
    Owner,
}

/// The H4 bytes of R's event `code` with a status of success, then `peer`, then `rest`.
fn with_status(code: u8, peer: [u8; 6], rest: &[u8]) -> Vec<u8> {
    let mut p = vec![0];
    p.extend_from_slice(&peer);
    p.extend_from_slice(rest);
    event(code, &p)
}

/// A kind of pairing: its name, and its packets in order, R's events and the link owner's
/// commands.
type Case = (&'static str, Vec<(By, Vec<u8>)>);

/// Each kind of pairing on the link to `peer` on `handle`.
fn pairing_cases(peer: [u8; 6], handle: u16) -> Vec<Case> {
    let [lo, hi] = handle.to_le_bytes();
    let features = [0x0b, 0, 0, 0, 0, 0, 0, 0];
    let io = [0x01, 0x00, 0x03];
    let passkey = [0x40, 0xe2, 0x01, 0x00];
    let key = [0x5a; 16];
    let mut pin = vec![4, b'1', b'2', b'3', b'4'];
    pin.resize(17, 0);
    let mut notified = key.to_vec();
    notified.push(0x04);
    let notification = about(hci::LINK_KEY_NOTIFICATION, peer, &notified);
    let complete = with_status(hci::SIMPLE_PAIRING_COMPLETE, peer, &[]);
    vec![
        (
            "IO capability",
            vec![
                (By::R, about(hci::REMOTE_HOST_FEATURES, peer, &features)),
                (By::R, about(hci::IO_CAPABILITY_REQUEST, peer, &[])),
                (By::Owner, naming(0x042b, peer, &io)),
                (By::R, about(hci::IO_CAPABILITY_RESPONSE, peer, &io)),
            ],
        ),
        (
            "confirmation",
            vec![
                (By::R, about(hci::USER_CONFIRMATION_REQUEST, peer, &passkey)),
                (By::Owner, naming(0x042c, peer, &[])),
            ],
        ),
        (
            "passkey",
            vec![
                (By::R, about(hci::USER_PASSKEY_REQUEST, peer, &[])),
                (By::Owner, naming(0x042e, peer, &passkey)),
                (By::R, about(hci::USER_PASSKEY_NOTIFICATION, peer, &passkey)),
                (By::R, about(hci::KEYPRESS_NOTIFICATION, peer, &[0x01])),
            ],
        ),
        (
            "out of band",
            vec![
                (By::R, about(hci::REMOTE_OOB_DATA_REQUEST, peer, &[])),
                (By::Owner, naming(0x0433, peer, &[])),
            ],
        ),
        (
            "PIN",
            vec![
                (By::R, about(hci::PIN_CODE_REQUEST, peer, &[])),
                (By::Owner, naming(0x040d, peer, &pin)),
            ],
        ),
        (
            "link key request",
            vec![
                (By::R, about(hci::LINK_KEY_REQUEST, peer, &[])),
                (By::Owner, naming(0x040b, peer, &key)),
            ],
        ),
        ("link key notification", vec![(By::R, notification)]),
        ("simple pairing complete", vec![(By::R, complete)]),
        (
            "authentication",
            vec![
                (By::Owner, command(0x0411, &[lo, hi])),
                (By::R, event(hci::AUTHENTICATION_COMPLETE, &[0, lo, hi])),
            ],
        ),
        (
            "encryption",
            vec![
                (By::Owner, command(0x0413, &[lo, hi, 1])),
                (By::R, event(hci::ENCRYPTION_CHANGE, &[0, lo, hi, 1])),
            ],
        ),
    ]
}

/// The pairing on a classic link follows the link's owner, the stack making its key: R's
/// pairing events for the guest's link go to the guest alone and the guest's replies and
/// commands for it reach R, and the same for the host's link and the host.
#[test]
fn pairing_events_follow_the_link_owner() {
    let mut a = guest_linked(HEADSET, 0x0041);
    a.input(End::Real, &connection_complete(0, 0x0040, SPEAKER));
    drain(&mut a, End::Host);
    let links = [
        (End::Guest, End::Host, HEADSET, 0x0041),
        (End::Host, End::Guest, SPEAKER, 0x0040),
    ];
    for (owner, other, peer, handle) in links {
        for (case, packets) in pairing_cases(peer, handle) {
            for (by, packet) in packets {
                match by {
                    By::R => {
                        a.input(End::Real, &packet);
                        let heard = drain(&mut a, owner);
                        assert_eq!(heard, vec![packet], "{case}: to {owner:?}");
                    }
                    By::Owner => {
                        a.input(owner, &packet);
                        let sent = answer_r(&mut a);
                        assert_eq!(sent, vec![packet], "{case}: from {owner:?}");
                        assert_eq!(drain(&mut a, owner).len(), 1, "{case}: R's answer");
                    }
                }
                assert!(drain(&mut a, other).is_empty(), "{case}");
            }
        }
    }
}

/// A pairing reply naming a peer reaches R only from the stack whose link to the peer it is:
/// the host's for the guest's peer, the guest's for the host's, and the guest's for a peer no
/// stack has a link to are refused with Unknown Connection Identifier and counted. R's pairing
/// request about a peer no stack has a link to goes to the host, whose reply reaches R.
#[test]
fn a_reply_for_a_peer_a_stack_does_not_own_is_refused() {
    let mut a = guest_linked(HEADSET, 0x0041);
    a.input(End::Real, &connection_complete(0, 0x0040, SPEAKER));
    drain(&mut a, End::Host);
    let negative = |peer: [u8; 6]| naming(0x040c, peer, &[]);
    let refused = |peer: [u8; 6]| {
        let mut returns = vec![hci::UNKNOWN_CONNECTION];
        returns.extend_from_slice(&peer);
        hci::command_complete(0x040c, &returns)
    };
    a.input(End::Host, &negative(HEADSET));
    a.input(End::Guest, &negative(SPEAKER));
    a.input(End::Guest, &negative(KEYBOARD));
    assert!(a.next_packet(End::Real).is_none());
    assert_eq!(drain(&mut a, End::Host), vec![refused(HEADSET)]);
    let heard = drain(&mut a, End::Guest);
    assert_eq!(heard, vec![refused(SPEAKER), refused(KEYBOARD)]);
    assert_eq!(a.count(HOST_NAMES_GUESTS), 1);
    assert_eq!(a.count(GUEST_NAMES_HOSTS), 1);
    assert_eq!(a.count(GUEST_NAMES_NONE), 1);
    let request = about(hci::LINK_KEY_REQUEST, KEYBOARD, &[]);
    a.input(End::Real, &request);
    assert_eq!(drain(&mut a, End::Host), vec![request]);
    assert!(drain(&mut a, End::Guest).is_empty());
    a.input(End::Host, &negative(KEYBOARD));
    assert_eq!(answer_r(&mut a), vec![negative(KEYBOARD)]);
}

/// Switch Role names its peer by address: it reaches R only from the stack whose link to the
/// peer it is, and R's Role Change for the peer goes to that stack alone.
#[test]
fn switch_role_by_address_follows_the_link_owner() {
    let mut a = guest_linked(HEADSET, 0x0041);
    a.input(End::Real, &connection_complete(0, 0x0040, SPEAKER));
    drain(&mut a, End::Host);
    let switch = |peer: [u8; 6]| naming(0x080b, peer, &[0x00]);
    a.input(End::Host, &switch(HEADSET));
    a.input(End::Guest, &switch(SPEAKER));
    assert!(a.next_packet(End::Real).is_none());
    assert_eq!(drain(&mut a, End::Host), vec![status(0x080b, 0x02)]);
    assert_eq!(drain(&mut a, End::Guest), vec![status(0x080b, 0x02)]);
    a.input(End::Guest, &switch(HEADSET));
    assert_eq!(answer_r(&mut a), vec![switch(HEADSET)]);
    assert_eq!(drain(&mut a, End::Guest), vec![status(0x080b, 0)]);
    let changed = |peer: [u8; 6]| with_status(hci::ROLE_CHANGE, peer, &[0x00]);
    a.input(End::Real, &changed(HEADSET));
    a.input(End::Real, &changed(SPEAKER));
    assert_eq!(drain(&mut a, End::Guest), vec![changed(HEADSET)]);
    assert_eq!(drain(&mut a, End::Host), vec![changed(SPEAKER)]);
}

/// R's Role Change, Sniff Subrating and Mode Change for the guest's classic link go to the
/// guest alone: the first by the peer's address, the others by the link's handle.
#[test]
fn role_switch_sniff_and_mode_change_on_a_guest_link_go_to_the_guest() {
    let mut a = guest_linked(HEADSET, 0x0041);
    let role = with_status(hci::ROLE_CHANGE, HEADSET, &[0x01]);
    let subrated = [0, 0x41, 0, 0x10, 0, 0x10, 0, 0x20, 0, 0x20, 0];
    let subrating = event(hci::SNIFF_SUBRATING, &subrated);
    let mode = event(hci::MODE_CHANGE, &[0, 0x41, 0x00, 0x02, 0x20, 0x00]);
    for e in [&role, &subrating, &mode] {
        a.input(End::Real, e);
    }
    assert_eq!(drain(&mut a, End::Guest), vec![role, subrating, mode]);
    assert!(drain(&mut a, End::Host).is_empty());
}

/// R's Connection Complete for a link no create made and no request offered, as the host's
/// suspend filter accepts a request itself, is the host's: the host hears it, the guest's
/// command on its handle is refused, and the guest's create toward its peer is answered ACL
/// Connection Already Exists.
#[test]
fn an_auto_accepted_link_with_no_request_is_the_hosts() {
    let mut a = raw();
    let done = connection_complete(0, 0x0042, KEYBOARD);
    a.input(End::Real, &done);
    assert_eq!(drain(&mut a, End::Host), vec![done]);
    assert!(drain(&mut a, End::Guest).is_empty());
    a.input(End::Guest, &command(0x0809, &[0x42, 0x00]));
    a.input(End::Guest, &command(0x0405, &create_connection(KEYBOARD)));
    assert!(a.next_packet(End::Real).is_none());
    let role = hci::command_complete(0x0809, &[hci::UNKNOWN_CONNECTION]);
    let exists = status(0x0405, hci::ACL_EXISTS);
    assert_eq!(drain(&mut a, End::Guest), vec![role, exists]);
}

/// R's Connection Request from a peer no stack has a link to goes to the host, as before, and
/// is offered to it: the guest's accept of it is refused and the guest's create toward the
/// peer is answered ACL Connection Already Exists, while the host's accept reaches R and R's
/// Connection Complete gives the host the link.
#[test]
fn a_connection_request_goes_to_the_host_and_its_accept_gives_it_the_link() {
    let mut a = raw();
    let request = connection_request(KEYBOARD);
    a.input(End::Real, &request);
    assert_eq!(drain(&mut a, End::Host), vec![request]);
    assert!(drain(&mut a, End::Guest).is_empty());
    let accept = naming(0x0409, KEYBOARD, &[0x01]);
    a.input(End::Guest, &accept);
    a.input(End::Guest, &command(0x0405, &create_connection(KEYBOARD)));
    assert!(a.next_packet(End::Real).is_none());
    let refused = vec![status(0x0409, 0x02), status(0x0405, hci::ACL_EXISTS)];
    assert_eq!(drain(&mut a, End::Guest), refused);
    assert_eq!(a.count(GUEST_NAMES_HOSTS), 1);
    assert_eq!(a.count(GUEST_CREATE_TO_HOSTS), 1);
    a.input(End::Host, &accept);
    assert_eq!(answer_r(&mut a), vec![accept]);
    assert_eq!(drain(&mut a, End::Host), vec![status(0x0409, 0)]);
    let done = connection_complete(0, 0x0042, KEYBOARD);
    a.input(End::Real, &done);
    assert_eq!(drain(&mut a, End::Host), vec![done]);
    assert!(drain(&mut a, End::Guest).is_empty());
}

/// R's Connection Request from a peer a stack has a pending create to goes to that stack: here
/// the guest's, waiting behind the host's create. The host's accept of it is refused; the
/// guest's reaches R and ends the guest's waiting create, and R's Connection Complete gives the
/// guest the link and its handle.
#[test]
fn the_guests_accept_gives_it_the_handle_and_the_others_accept_is_refused() {
    let mut a = raw();
    a.input(End::Host, &command(0x0405, &create_connection(SPEAKER)));
    assert_eq!(opcodes(&answer_r(&mut a)), vec![0x0405]);
    drain(&mut a, End::Host);
    a.input(End::Guest, &command(0x0405, &create_connection(HEADSET)));
    assert_eq!(drain(&mut a, End::Guest), vec![status(0x0405, 0)]);
    let request = connection_request(HEADSET);
    a.input(End::Real, &request);
    assert_eq!(drain(&mut a, End::Guest), vec![request]);
    assert!(drain(&mut a, End::Host).is_empty());
    let accept = naming(0x0409, HEADSET, &[0x01]);
    a.input(End::Host, &accept);
    assert!(a.next_packet(End::Real).is_none());
    assert_eq!(drain(&mut a, End::Host), vec![status(0x0409, 0x02)]);
    a.input(End::Guest, &accept);
    assert_eq!(answer_r(&mut a), vec![accept]);
    assert_eq!(drain(&mut a, End::Guest), vec![status(0x0409, 0)]);
    let done = connection_complete(0, 0x0041, HEADSET);
    a.input(End::Real, &done);
    assert_eq!(drain(&mut a, End::Guest), vec![done]);
    assert_eq!(a.owners.given(0x0041), Some(Stack::Guest));
    a.input(End::Real, &connection_complete(0, 0x0040, SPEAKER));
    assert_eq!(drain(&mut a, End::Host).len(), 1);
    assert!(a.next_packet(End::Real).is_none(), "its create ended");
}

/// A stack's reject of the request offered to it reaches R, and R's failed Connection Complete
/// goes to that stack, ending the offer: the guest's create toward the peer, still waiting, is
/// then made once R is free.
#[test]
fn a_rejected_request_ends_for_the_stack_offered_it() {
    let mut a = raw();
    a.input(End::Host, &command(0x0405, &create_connection(SPEAKER)));
    answer_r(&mut a);
    drain(&mut a, End::Host);
    let toward_headset = command(0x0405, &create_connection(HEADSET));
    a.input(End::Guest, &toward_headset);
    a.input(End::Real, &connection_request(HEADSET));
    drain(&mut a, End::Guest);
    let reject = naming(0x040a, HEADSET, &[0x0f]);
    a.input(End::Guest, &reject);
    assert_eq!(answer_r(&mut a), vec![reject]);
    assert_eq!(drain(&mut a, End::Guest), vec![status(0x040a, 0)]);
    let rejected = connection_complete(0x0f, 0, HEADSET);
    a.input(End::Real, &rejected);
    assert_eq!(drain(&mut a, End::Guest), vec![rejected]);
    assert!(drain(&mut a, End::Host).is_empty());
    a.input(End::Real, &connection_complete(0, 0x0040, SPEAKER));
    assert_eq!(answer_r(&mut a), vec![toward_headset]);
}

/// The requests kept offered are bounded: R's Connection Request past them still goes to the
/// host, untracked and counted, and the host's accept of it reaches R and makes the host's
/// link, as every request did before.
#[test]
fn a_connection_request_past_the_offers_kept_is_the_hosts_untracked() {
    let mut a = raw();
    let mut last = [0u8; 6];
    for i in 0..=MAX_OFFERS {
        last = [0x40, 0x41, 0x42, 0x43, 0x44, u8::try_from(i).unwrap()];
        let request = connection_request(last);
        a.input(End::Real, &request);
        assert_eq!(drain(&mut a, End::Host), vec![request]);
    }
    assert_eq!(a.count(OFFERS_FULL), 1);
    let accept = naming(0x0409, last, &[0x01]);
    a.input(End::Host, &accept);
    assert_eq!(answer_r(&mut a), vec![accept]);
    let done = connection_complete(0, 0x0042, last);
    a.input(End::Real, &done);
    assert_eq!(drain(&mut a, End::Host), vec![status(0x0409, 0), done]);
}

/// Each of the guest's connects and pairings that comes to nothing is noted, with what ended it,
/// the controller's status and what the adapter did beside it, and with no address; one that makes
/// its link, and the host's own, are not.
#[test]
fn how_the_guests_connects_end_is_noted() {
    let mut a = raw();
    let toward = |peer| command(0x0405, &create_connection(peer));
    // The host connects the headset, then has it.
    a.input(End::Host, &toward(HEADSET));
    answer_r(&mut a);
    a.input(End::Guest, &toward(HEADSET));
    a.input(End::Real, &connection_complete(0, 0x0040, HEADSET));
    a.input(End::Guest, &toward(HEADSET));
    // R refuses one, and one ends in Page Timeout while the host searches.
    a.input(End::Guest, &toward(SPEAKER));
    let _ = a.next_packet(End::Real);
    a.input(End::Real, &status(0x0405, 0x0c));
    a.input(End::Host, &command(0x0401, &[0x33, 0x8b, 0x9e, 8, 0]));
    answer_r(&mut a);
    for _ in 0..2 {
        a.input(End::Guest, &toward(SPEAKER));
        answer_r(&mut a);
        a.input(End::Real, &connection_complete(0x04, 0, SPEAKER));
        answer_r(&mut a);
    }
    a.input(End::Host, &command(0x0402, &[]));
    answer_r(&mut a);
    // One gives way to the host's, and then makes its link, which ends before a pairing did.
    a.input(End::Guest, &toward(SPEAKER));
    answer_r(&mut a);
    a.input(End::Host, &toward(KEYBOARD));
    a.at(a.deadline().unwrap());
    answer_r(&mut a);
    a.input(End::Real, &connection_complete(0x02, 0, SPEAKER));
    answer_r(&mut a);
    a.input(End::Real, &connection_complete(0x04, 0, KEYBOARD));
    answer_r(&mut a);
    a.input(End::Real, &connection_complete(0, 0x0041, SPEAKER));
    a.input(
        End::Real,
        &event(hci::DISCONNECTION_COMPLETE, &[0, 0x41, 0, 0x13]),
    );
    // The next one's pairing fails.
    a.input(End::Guest, &toward(SPEAKER));
    answer_r(&mut a);
    a.input(End::Real, &connection_complete(0, 0x0041, SPEAKER));
    a.input(
        End::Real,
        &event(hci::AUTHENTICATION_COMPLETE, &[0x05, 0x41, 0]),
    );
    a.input(
        End::Real,
        &event(hci::DISCONNECTION_COMPLETE, &[0, 0x41, 0, 0x13]),
    );
    let want = [
        (
            "connect was refused: the host has the device, status 0x0b",
            1,
        ),
        (
            "connect was refused: the host connects the device, status 0x0b",
            1,
        ),
        ("connect was refused by the adapter, status 0x0c", 1),
        ("connect failed, status 0x04", 2),
        ("connect gave way to the host's, status 0x02", 1),
        ("pairing failed, status 0x05", 1),
        ("link ended before a pairing on it, status 0x13", 1),
    ]
    .map(|(ending, n)| {
        let beside = match n {
            2 => "while the host searched",
            _ => "with nothing beside it",
        };
        (format!("the guest's {ending}, {beside}"), n)
    });
    assert_eq!(a.connects(), want);
}
