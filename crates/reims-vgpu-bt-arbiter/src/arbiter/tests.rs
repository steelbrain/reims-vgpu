use super::{
    ADVERTISING_WITHOUT_EXTENDED, Arbiter, Config, End, OUT_BYTES, OWN_STEPS, SCRIPT_STEPS,
    STACK_CREDITS, Stack,
};
use crate::bits;
use crate::drv;
use crate::hci;
use crate::rig::{Rig, acl, command, drain, event, opcode};
use crate::scan::SEEN;
use crate::virt::Caps;
use reims_vgpu_wireless::bluetooth::{h4, sharing};

const GUEST_HANDLE: u16 = 0x0001;
const HOST_HANDLE: u16 = 0x0002;
const GUEST_ADDRESS: [u8; 6] = [0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0xcf];

/// An arbiter whose init of R ended, over a virtual R with the default capabilities, with the
/// guest's identity, and whose guest owns [`GUEST_HANDLE`].
fn arbiter() -> Arbiter {
    let config = Config {
        guest_address: Some(GUEST_ADDRESS),
        ..Config::default()
    };
    let mut rig = Rig::with(config, Caps::default());
    rig.settle();
    let mut a = rig.a;
    assert!(a.ready());
    a.owners.give(GUEST_HANDLE, Stack::Guest).unwrap();
    a.buffers.opened(GUEST_HANDLE, true).unwrap();
    a.buffers.opened(HOST_HANDLE, true).unwrap();
    a
}

/// The H4 bytes of R's Connection Complete with `status` for a BR/EDR link of `link_type` on
/// `handle`.
fn connection_complete(status: u8, handle: u16, link_type: u8) -> Vec<u8> {
    let mut p = vec![status];
    p.extend_from_slice(&handle.to_le_bytes());
    p.extend_from_slice(&[0xa1, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, link_type, 0]);
    event(hci::CONNECTION_COMPLETE, &p)
}

/// The H4 bytes of Number Of Completed Packets with `pairs` of a handle and its count.
fn nocp(pairs: &[(u16, u16)]) -> Vec<u8> {
    let mut p = vec![u8::try_from(pairs.len()).unwrap()];
    for (handle, n) in pairs {
        p.extend_from_slice(&handle.to_le_bytes());
        p.extend_from_slice(&n.to_le_bytes());
    }
    event(hci::NUMBER_OF_COMPLETED_PACKETS, &p)
}

/// R, scripted: answers every command waiting for it with a Command Complete of success that
/// allows `credits` more, and returns their opcodes in order.
fn answer_all(a: &mut Arbiter, credits: u8) -> Vec<u16> {
    let mut seen = Vec::new();
    while let Some(p) = a.next_packet(End::Real) {
        let op = opcode(&p);
        seen.push(op);
        let [lo, hi] = op.to_le_bytes();
        a.input(
            End::Real,
            &event(hci::COMMAND_COMPLETE, &[credits, lo, hi, 0]),
        );
    }
    seen
}

/// The status and opcode of an answer a stack got: a Command Complete's or a Command Status's.
fn answer(packet: &[u8]) -> (u8, u16, u8) {
    assert_eq!(packet[0], hci::EVENT, "an event: {packet:02x?}");
    match packet[1] {
        hci::COMMAND_COMPLETE => (
            packet[6],
            u16::from_le_bytes([packet[4], packet[5]]),
            packet[3],
        ),
        hci::COMMAND_STATUS => (
            packet[3],
            u16::from_le_bytes([packet[5], packet[6]]),
            packet[4],
        ),
        code => panic!("not an answer: event {code:#04x}"),
    }
}

/// R4: a guest that floods commands holds the host's command back by at most the one command R
/// has in flight; the host's goes next, ahead of the guest's queued one.
#[test]
fn host_command_waits_at_most_one_guest_command() {
    let mut a = arbiter();
    let mut flood = Vec::new();
    for _ in 0..50 {
        flood.extend(command(0x1405, &GUEST_HANDLE.to_le_bytes())); // Read RSSI
    }
    a.input(End::Guest, &flood);
    a.input(End::Host, &command(0x0c14, &[])); // Read Local Name
    let first = a.next_packet(End::Real).unwrap();
    assert_eq!(opcode(&first), 0x1405);
    assert!(a.next_packet(End::Real).is_none(), "one command at a time");
    a.input(
        End::Real,
        &event(hci::COMMAND_COMPLETE, &[1, 0x05, 0x14, 0]),
    );
    let order = answer_all(&mut a, 1);
    assert_eq!(order, vec![0x0c14, 0x1405], "the host's command goes next");
    let host = drain(&mut a, End::Host);
    assert_eq!(host.len(), 1);
    assert_eq!(answer(&host[0]), (0, 0x0c14, 1));
}

/// A stack has at most its credit's commands queued: the rest are refused at once with Command
/// Disallowed, so a flood never grows the queue.
#[test]
fn stack_queue_past_its_credit_is_refused_not_grown() {
    let mut a = arbiter();
    let mut flood = Vec::new();
    for _ in 0..50 {
        flood.extend(command(0x1405, &GUEST_HANDLE.to_le_bytes()));
    }
    a.input(End::Guest, &flood);
    assert!(a.queued.get(Stack::Guest).len() <= STACK_CREDITS);
    let refused = drain(&mut a, End::Guest);
    // One in flight, one queued, the rest refused.
    assert_eq!(refused.len(), 50 - 1 - STACK_CREDITS);
    for p in &refused {
        assert_eq!(answer(p), (hci::COMMAND_DISALLOWED, 0x1405, 1));
    }
    assert_eq!(a.count("a command from G past its credit, refused"), 48);
}

/// R13: vendor commands (a patch's download and launch, an address write, any other) and the
/// stored link keys' writes reach R from neither stack; each is answered as a controller that
/// does not know it.
#[test]
fn vendor_patch_and_stored_key_writes_never_reach_r() {
    let classes: &[(&str, u16, &[u8])] = &[
        ("vendor: address write", 0xfc01, &[1, 2, 3, 4, 5, 6]),
        ("patch: a block's download", 0xfc4c, &[0, 0, 0, 0, 9, 9]),
        ("patch: its launch", 0xfc4e, &[0, 0, 0, 0]),
        ("vendor: any other", 0xfc20, &[]),
        ("stored keys: write", 0x0c11, &[1, 1, 2, 3, 4, 5, 6]),
        ("stored keys: delete", 0x0c12, &[0, 0, 0, 0, 0, 0, 1]),
    ];
    for stack in [Stack::Host, Stack::Guest] {
        let mut a = arbiter();
        for (what, op, params) in classes {
            a.input(stack.end(), &command(*op, params));
            assert!(
                a.next_packet(End::Real).is_none(),
                "{what} from {stack:?} reached R"
            );
            let got = drain(&mut a, stack.end());
            assert_eq!(got.len(), 1, "{what} from {stack:?}");
            assert_eq!(answer(&got[0]), (hci::UNKNOWN_COMMAND, *op, 1), "{what}");
        }
    }
}

/// A command naming another stack's handle gets Unknown Connection Identifier from the
/// arbiter and never reaches R; on its own handle it does.
#[test]
fn commands_naming_another_stacks_handle_get_unknown_connection() {
    let mut a = arbiter();
    let disconnect = |h: u16| {
        let [lo, hi] = h.to_le_bytes();
        command(0x0406, &[lo, hi, 0x13])
    };
    a.input(End::Host, &disconnect(GUEST_HANDLE));
    a.input(End::Guest, &disconnect(HOST_HANDLE));
    assert!(a.next_packet(End::Real).is_none());
    let h = drain(&mut a, End::Host);
    let g = drain(&mut a, End::Guest);
    assert_eq!(h.len(), 1);
    assert_eq!(g.len(), 1);
    // Disconnect is answered with a Command Status.
    assert_eq!(h[0][1], hci::COMMAND_STATUS);
    assert_eq!(answer(&h[0]), (hci::UNKNOWN_CONNECTION, 0x0406, 1));
    assert_eq!(answer(&g[0]), (hci::UNKNOWN_CONNECTION, 0x0406, 1));
    a.input(End::Guest, &disconnect(GUEST_HANDLE));
    assert_eq!(answer_all(&mut a, 1), vec![0x0406]);
    a.input(End::Host, &disconnect(HOST_HANDLE));
    assert_eq!(answer_all(&mut a, 1), vec![0x0406]);
}

/// R's events about a handle go to the handle's owner alone; those about no handle go to the
/// host. (The host asks for every LE event; the guest gets those of its default mask.)
#[test]
fn handle_events_go_to_their_owner() {
    let mut a = arbiter();
    a.input(End::Host, &command(0x2001, &[0xff; 8]));
    assert_eq!(answer_all(&mut a, 1), vec![0x2001]);
    drain(&mut a, End::Host);
    let g = GUEST_HANDLE.to_le_bytes();
    let h = HOST_HANDLE.to_le_bytes();
    let to_guest = [
        event(hci::ENCRYPTION_CHANGE, &[0, g[0], g[1], 1]),
        event(
            hci::LE_META,
            &[0x05, g[0], g[1], 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ),
        event(hci::LE_META, &[0x03, 0, g[0], g[1], 6, 0, 0, 0, 0x48, 0]),
        event(hci::AUTHENTICATED_PAYLOAD_TIMEOUT_EXPIRED, &[g[0], g[1]]),
    ];
    let to_host = [
        event(hci::ENCRYPTION_CHANGE, &[0, h[0], h[1], 1]),
        event(
            hci::LE_META,
            &[0x07, h[0], h[1], 0xfb, 0, 0x48, 0x08, 0xfb, 0, 0x48, 0x08],
        ),
        event(0x10, &[0x01]), // Hardware Error
    ];
    for e in to_guest.iter().chain(&to_host) {
        a.input(End::Real, e);
    }
    assert_eq!(drain(&mut a, End::Guest), to_guest.to_vec());
    assert_eq!(drain(&mut a, End::Host), to_host.to_vec());
}

/// A peer's request for other connection parameters goes to the link's stack where its LE event
/// mask asks for it. Where it does not, as macOS's does not, the arbiter refuses the request, as a
/// controller does for a host that masks it: R, told of it for the other stack's mask, waits for
/// an answer.
#[test]
fn a_parameter_request_the_guest_masks_is_refused_for_it() {
    let mut a = arbiter();
    a.input(End::Host, &command(0x2001, &[0xff; 8]));
    answer_all(&mut a, 1);
    drain(&mut a, End::Host);
    let [lo, hi] = GUEST_HANDLE.to_le_bytes();
    let asked = event(hci::LE_META, &[0x06, lo, hi, 6, 0, 6, 0, 0, 0, 0x48, 0]);
    a.input(End::Real, &asked);
    let refused = a.next_packet(End::Real);
    assert_eq!(refused, Some(command(0x2021, &[lo, hi, 0x1a])));
    let done = event(hci::COMMAND_COMPLETE, &[1, 0x21, 0x20, 0, lo, hi]);
    a.input(End::Real, &done);
    for end in [End::Guest, End::Host] {
        assert!(drain(&mut a, end).is_empty(), "{end:?} hears nothing");
    }
    a.input(End::Guest, &command(0x2001, &[0x3f, 0, 0, 0, 0, 0, 0, 0]));
    answer_all(&mut a, 1);
    drain(&mut a, End::Guest);
    a.input(End::Real, &asked);
    assert!(a.next_packet(End::Real).is_none(), "the guest answers");
    assert_eq!(drain(&mut a, End::Guest), vec![asked]);
}

/// A link's Disconnection Complete goes to its owner, and then its handle is no stack's.
#[test]
fn disconnection_frees_the_handle() {
    let mut a = arbiter();
    let g = GUEST_HANDLE.to_le_bytes();
    let done = event(hci::DISCONNECTION_COMPLETE, &[0, g[0], g[1], 0x13]);
    a.input(End::Real, &done);
    assert_eq!(drain(&mut a, End::Guest), vec![done]);
    assert_eq!(a.owners.owner(GUEST_HANDLE), Stack::Host);
    assert!(a.owners.is_empty());
}

/// ACL data goes by its handle both ways: R's to the handle's owner, a stack's to R only on its
/// own handle.
#[test]
fn acl_goes_by_handle_both_ways() {
    let mut a = arbiter();
    a.input(End::Real, &acl(GUEST_HANDLE, &[1, 2, 3]));
    a.input(End::Real, &acl(HOST_HANDLE, &[4, 5]));
    assert_eq!(
        drain(&mut a, End::Guest),
        vec![acl(GUEST_HANDLE, &[1, 2, 3])]
    );
    assert_eq!(drain(&mut a, End::Host), vec![acl(HOST_HANDLE, &[4, 5])]);
    a.input(End::Guest, &acl(HOST_HANDLE, &[6]));
    a.input(End::Host, &acl(GUEST_HANDLE, &[7]));
    assert!(a.next_packet(End::Real).is_none());
    a.input(End::Guest, &acl(GUEST_HANDLE, &[8]));
    a.input(End::Host, &acl(HOST_HANDLE, &[9]));
    assert_eq!(
        drain(&mut a, End::Real),
        vec![acl(GUEST_HANDLE, &[8]), acl(HOST_HANDLE, &[9])]
    );
    assert_eq!(
        a.count("ACL data from G on a handle not its own, dropped"),
        1
    );
    assert_eq!(
        a.count("ACL data from H on a handle not its own, dropped"),
        1
    );
}

/// R's answer goes to the stack whose command it answers, allowing that stack one command
/// whatever R allows; R's credit-only answer (opcode 0) goes to no stack.
#[test]
fn answers_go_to_the_sender_with_one_credit() {
    let mut a = arbiter();
    a.input(End::Real, &event(hci::COMMAND_COMPLETE, &[5, 0, 0]));
    assert!(drain(&mut a, End::Host).is_empty());
    a.input(End::Guest, &command(0x1405, &GUEST_HANDLE.to_le_bytes()));
    assert_eq!(opcode(&a.next_packet(End::Real).unwrap()), 0x1405);
    a.input(
        End::Real,
        &event(hci::COMMAND_COMPLETE, &[5, 0x05, 0x14, 0, 1, 0, 0xc4]),
    );
    assert!(drain(&mut a, End::Host).is_empty());
    assert_eq!(
        drain(&mut a, End::Guest),
        vec![event(
            hci::COMMAND_COMPLETE,
            &[1, 0x05, 0x14, 0, 1, 0, 0xc4]
        )]
    );
    // An answer to nothing in flight goes nowhere.
    a.input(
        End::Real,
        &event(hci::COMMAND_COMPLETE, &[1, 0x14, 0x0c, 0]),
    );
    assert!(drain(&mut a, End::Host).is_empty());
    assert!(drain(&mut a, End::Guest).is_empty());
}

/// While R says it can take no command, none is sent; its next credit sends the queued one.
#[test]
fn no_command_goes_to_r_without_its_credit() {
    let mut a = arbiter();
    a.input(End::Host, &command(0x0c14, &[]));
    assert_eq!(answer_all(&mut a, 0), vec![0x0c14]);
    a.input(End::Host, &command(0x0c23, &[])); // Read Class of Device
    assert!(a.next_packet(End::Real).is_none());
    a.input(End::Real, &event(hci::COMMAND_COMPLETE, &[1, 0, 0]));
    assert_eq!(opcode(&a.next_packet(End::Real).unwrap()), 0x0c23);
}

/// R10: on an R without LE extended advertising, the guest's advertising commands, legacy and
/// extended, are refused with Command Disallowed under a kind of their own, whose first is
/// logged and the rest counted, and the guest is told of none of them; on an R with it, none is
/// refused under that kind.
#[test]
fn legacy_only_r_refuses_the_guests_advertising_with_one_line() {
    let mut rig = Rig::new(Caps {
        extended: false,
        ..Caps::default()
    });
    rig.settle();
    for op in [0x2006_u16, 0x200a, 0x2039] {
        assert_eq!(
            rig.send(Stack::Guest, op, &[0]),
            vec![hci::COMMAND_DISALLOWED],
            "{op:#06x}"
        );
    }
    assert_eq!(rig.a.count(ADVERTISING_WITHOUT_EXTENDED), 3);
    let told = rig.send(Stack::Guest, 0x1002, &[]);
    let told: [u8; 64] = told[1..].try_into().unwrap();
    for op in (0x2006..=0x200a).chain(0x2035..=0x2040) {
        assert!(!bits::has(&told, op), "{op:#06x}");
    }
    assert_eq!(rig.send(Stack::Guest, 0x2003, &[])[2] & 0x10, 0);
    let mut extended = Rig::new(Caps::default());
    extended.settle();
    extended.send(Stack::Guest, 0x200a, &[0]);
    assert_eq!(extended.a.count(ADVERTISING_WITHOUT_EXTENDED), 0);
}

/// The guest's commands of the host's state, LE's among them, are refused with Command
/// Disallowed (its Reset, its own view's, is not one of them; nor are the settings BR/EDR's
/// state keeps for each stack, nor its inquiry); its SCO and ISO data are dropped. The host's
/// scan enable goes onto R's merged scan: its parameters, then its enable.
#[test]
fn guest_commands_of_the_hosts_state_are_refused() {
    let mut a = arbiter();
    for op in [0x202e_u16, 0x0c59, 0x0c2a] {
        a.input(End::Guest, &command(op, &[0]));
        assert!(a.next_packet(End::Real).is_none(), "{op:#06x}");
        let got = drain(&mut a, End::Guest);
        assert_eq!(answer(&got[0]).0, hci::COMMAND_DISALLOWED);
    }
    a.input(End::Guest, &[hci::SCO, 0x01, 0x00, 0x01, 0xaa]);
    a.input(End::Guest, &[hci::ISO, 0x01, 0x00, 0x01, 0x00, 0xaa]);
    assert!(a.next_packet(End::Real).is_none());
    a.input(End::Host, &command(0x200c, &[1, 0]));
    assert_eq!(answer_all(&mut a, 1), vec![0x2041, 0x2042]);
}

/// The packets waiting for an end are bounded: past its bytes, a packet is dropped whole and
/// counted, and the end never holds more.
#[test]
fn output_queue_past_its_budget_drops_whole() {
    let mut a = Arbiter::new(Config {
        out_bytes: 20,
        ..Config::default()
    });
    for _ in 0..10 {
        a.input(End::Real, &event(0x10, &[1, 2, 3, 4, 5]));
        assert!(a.waiting(End::Host) <= 20);
    }
    // Each is 8 bytes: two fit.
    assert_eq!(drain(&mut a, End::Host).len(), 2);
    assert_eq!(a.count("a packet for H dropped: its queue was full"), 8);
    assert_eq!(Config::default().out_bytes, OUT_BYTES);
}

/// A tiny xorshift, so the random test repeats.
struct Rng(u64);

impl Rng {
    fn step(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: u64) -> u64 {
        self.step() % n
    }
}

/// No panic path from any end: random bytes, and random packets with well-formed headers, on
/// every end, never panic the arbiter, and no end's packets grow past its bound.
#[test]
fn random_bytes_on_every_end_never_panic() {
    let mut rng = Rng(0x5eed_1234_abcd_0001);
    let mut a = arbiter();
    for round in 0..60_000 {
        let end = End::ALL[usize::try_from(rng.below(3)).unwrap()];
        let mut bytes = Vec::new();
        if round % 2 == 0 {
            let len = usize::try_from(rng.below(300)).unwrap();
            bytes.extend((0..len).map(|_| rng.step() as u8));
        } else {
            let kind = match rng.below(6) {
                0 => hci::COMMAND,
                1 => hci::ACL,
                2 => hci::SCO,
                3 => hci::EVENT,
                4 => hci::ISO,
                _ => h4::DRV,
            };
            let len = usize::try_from(rng.below(40)).unwrap();
            bytes.push(kind);
            match kind {
                hci::COMMAND => {
                    let ops = [
                        0x0406_u16, 0x1405, 0x2019, 0xfc01, 0x0c11, 0x200c, 0x0c03, 0x2001, 0x2005,
                        0x2006, 0x2008, 0x200a, 0x200d, 0x200e, 0x2035, 0x2036, 0x2039, 0x203c,
                        0x203d, 0x2042, 0x2043, 0x200b, 0x2041, 0x2010, 0x2011, 0x2012, 0x2027,
                        0x2028, 0x2029, 0x202b, 0x202d, 0x204e,
                    ];
                    let op = ops[usize::try_from(rng.below(ops.len() as u64)).unwrap()];
                    bytes.extend_from_slice(&op.to_le_bytes());
                    bytes.push(len as u8);
                }
                hci::EVENT => {
                    let codes = [0x0e_u8, 0x0f, 0x05, 0x08, 0x3e, 0x57, 0x13, 0x10];
                    let code = codes[usize::try_from(rng.below(8)).unwrap()];
                    bytes.push(code);
                    bytes.push(len as u8);
                    if code == hci::LE_META && len > 0 {
                        // A connection's completion, a set's end, a scan request or an
                        // advertising report, mostly.
                        let subevents = [
                            0x01_u8, 0x0a, 0x29, 0x12, 0x13, 0x05, 0x07, 0x02, 0x0b, 0x0d, 0x11,
                        ];
                        bytes.push(subevents[usize::try_from(rng.below(11)).unwrap()]);
                        bytes.extend((1..len).map(|_| rng.below(4) as u8));
                        a.input(end, &bytes);
                        continue;
                    }
                }
                hci::ACL | hci::ISO => {
                    bytes.extend_from_slice(&(rng.below(4) as u16).to_le_bytes());
                    bytes.extend_from_slice(&(len as u16).to_le_bytes());
                }
                h4::DRV => {
                    // A driver's answer to Read Info or Supported Altsettings, or a command.
                    bytes.extend_from_slice(&(rng.below(2) as u16).to_le_bytes());
                    bytes.extend_from_slice(&(len as u16).to_le_bytes());
                    let ops = [drv::READ_INFO, drv::SUPPORTED_ALTSETTINGS];
                    let op = ops[usize::try_from(rng.below(2)).unwrap()];
                    if len >= 2 {
                        bytes.extend_from_slice(&op.to_le_bytes());
                        bytes.extend((2..len).map(|_| rng.below(8) as u8));
                        a.input(end, &bytes);
                        continue;
                    }
                }
                _ => {
                    bytes.extend_from_slice(&(rng.below(4) as u16).to_le_bytes());
                    bytes.push(len as u8);
                }
            }
            bytes.extend((0..len).map(|_| rng.step() as u8));
        }
        a.input(end, &bytes);
        if round % 97 == 0 {
            a.at(round * 20);
        }
        for e in End::ALL {
            assert!(a.waiting(e) <= OUT_BYTES);
            if rng.below(4) == 0 {
                drain(&mut a, e);
            }
        }
        assert!(a.queued.get(Stack::Host).len() <= STACK_CREDITS);
        assert!(a.queued.get(Stack::Guest).len() <= STACK_CREDITS);
        assert!(a.owners.len() <= crate::owners::MAX_OWNED);
        assert!(a.sets.len() <= 4, "R's sets");
        assert!(a.held.len() <= 4 && a.ended_first.len() <= 4);
        assert!(a.own.len() <= OWN_STEPS);
        assert!(a.paused.len() <= 4, "R's sets");
        assert!(a.accept.len() <= 8 && a.resolving.len() <= 8, "R's lists");
        assert!(a.scans.host.seen.len() <= SEEN && a.scans.guest.seen.len() <= SEEN);
        assert!(a.scripts.host.len() <= SCRIPT_STEPS && a.scripts.guest.len() <= SCRIPT_STEPS);
    }
}

/// R's driver is the arbiter's alone to ask: a driver packet from either stack never reaches R,
/// is answered by nothing, and is counted.
#[test]
fn driver_packets_from_the_stacks_never_reach_r() {
    let mut a = arbiter();
    let read_info = [h4::DRV, 0x00, 0x00, 0x00, 0x00];
    a.input(End::Host, &read_info);
    a.input(End::Guest, &read_info);
    a.input(End::Guest, &[h4::DRV, 0x01, 0x04, 0x01, 0x00, 6]);
    assert!(a.next_packet(End::Real).is_none());
    assert!(a.next_packet(End::Host).is_none());
    assert!(a.next_packet(End::Guest).is_none());
    assert_eq!(a.count("a driver packet from H, dropped"), 1);
    assert_eq!(a.count("a driver packet from G, dropped"), 2);
}

/// A driver packet from R that answers no question of the arbiter's changes nothing and is
/// counted.
#[test]
fn a_driver_packet_from_r_to_no_question_is_counted() {
    let mut a = arbiter();
    let before = a.claims().cloned();
    a.input(
        End::Real,
        &[h4::DRV, 0x00, 0x00, 0x03, 0x00, 0x01, 0x04, 0x00],
    );
    assert_eq!(a.count(drv::NO_QUESTION), 1);
    assert_eq!(a.claims().cloned(), before);
    assert!(a.ready());
    assert!(a.next_packet(End::Real).is_none());
}

/// R3: R's Number Of Completed Packets is split by handle: each stack gets an event of its own
/// handles alone, a handle no stack was given being the host's; a count past the handles the
/// event carries reads only those, and an event of none goes nowhere.
#[test]
fn completions_go_to_each_handles_owner() {
    let mut a = arbiter();
    let all = nocp(&[(GUEST_HANDLE, 2), (HOST_HANDLE, 1), (0x0040, 5)]);
    a.input(End::Real, &all);
    let guest = nocp(&[(GUEST_HANDLE, 2)]);
    assert_eq!(drain(&mut a, End::Guest), vec![guest]);
    let host = nocp(&[(HOST_HANDLE, 1), (0x0040, 5)]);
    assert_eq!(drain(&mut a, End::Host), vec![host]);
    let mut short = nocp(&[(GUEST_HANDLE, 1)]);
    short[3] = 4;
    a.input(End::Real, &short);
    assert_eq!(drain(&mut a, End::Guest), vec![nocp(&[(GUEST_HANDLE, 1)])]);
    a.input(End::Real, &nocp(&[]));
    assert!(drain(&mut a, End::Host).is_empty());
    assert!(drain(&mut a, End::Guest).is_empty());
}

/// R3: a BR/EDR ACL link's Connection Complete makes a link the host's data counts on; a
/// synchronous link's, or a failed one's, makes none.
#[test]
fn a_br_edr_acl_links_completion_makes_a_link() {
    let mut a = arbiter();
    a.input(End::Real, &connection_complete(0x00, 0x0040, 0x00));
    a.input(End::Real, &connection_complete(0x04, 0x0041, 0x01));
    a.input(End::Real, &connection_complete(0x00, 0x0042, 0x01));
    assert_eq!(drain(&mut a, End::Host).len(), 3);
    for handle in [0x0040, 0x0041, 0x0042] {
        a.input(End::Host, &acl(handle, &[1]));
    }
    assert_eq!(drain(&mut a, End::Real), vec![acl(0x0042, &[1])]);
    assert_eq!(a.count("ACL data from H on no link of R's, dropped"), 2);
}

/// A stack's ACL data on a handle of its own that names no link of R's never reaches R, and is
/// counted.
#[test]
fn acl_data_on_no_link_never_reaches_r() {
    let mut a = arbiter();
    a.buffers.closed(GUEST_HANDLE);
    a.input(End::Guest, &acl(GUEST_HANDLE, &[1]));
    a.input(End::Host, &acl(0x0040, &[2]));
    assert!(a.next_packet(End::Real).is_none());
    assert_eq!(a.count("ACL data from G on no link of R's, dropped"), 1);
    assert_eq!(a.count("ACL data from H on no link of R's, dropped"), 1);
}

/// The commands macOS sends its adapter from its start until it scans, in order and each once,
/// as captured on 13.7.8 to 26.7.2, the same on each, and the two more that 11.7.11 sends; an
/// inquiry response's parameters are left zeros.
const MACOS_START: [(u16, &[u8]); 32] = [
    (0x0c03, &[]),
    (0x1001, &[]),
    (0x1002, &[]),
    (0x1009, &[]),
    (0x1003, &[]),
    (0x1004, &[2]),
    (0x2003, &[]),
    (0x0c01, &[0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x3f]),
    (0x2001, &[0x1f, 0, 0, 0, 0, 0, 0, 0]),
    (0x0c56, &[1]),
    (0x0c6d, &[1, 1]),
    (0x2002, &[]),
    (0x202f, &[]),
    (0x2024, &[0xfb, 0, 0x48, 0x08]),
    (0x201c, &[]),
    (0x200f, &[]),
    (0x1005, &[]),
    (0x0c33, &[0x01, 0x04, 0xff, 0x01, 0x00, 0x01, 0x00]),
    (0x0c31, &[0]),
    (0x080f, &[5, 0]),
    (0x0c16, &[0xa0, 0x1f]),
    (0x0c18, &[0, 0x20]),
    (0x0c1c, &[0, 0x08, 0x12, 0]),
    (0x0c1e, &[0, 0x08, 0x12, 0]),
    (0x0c47, &[0]),
    (0x2010, &[]),
    (0x0c26, &[0x60, 0]),
    (0x0c45, &[2]),
    (0x0c52, &[0; 241]),
    (0x0c24, &[0x04, 0x01, 0x38]),
    (0x200b, &[0, 0xe0, 0x01, 0x30, 0, 1, 0]),
    (0x200c, &[1, 1]),
];

/// Every command of macOS's start that the model sends the arbiter succeeds there, and is named
/// among the guest's where the model takes its name from the arbiter: macOS 26.7.2 leaves the
/// adapter off where one it needs is not named (LE Read Supported States). LE Read Maximum Data
/// Length alone is not named, as the guest is not told of the feature macOS asks it for.
#[test]
fn every_command_of_macos_start_is_named_and_succeeds() {
    let mut rig = Rig::new(Caps {
        kernel: true,
        ..Caps::default()
    });
    rig.settle();
    let named: [u8; 64] = rig.send(Stack::Guest, 0x1002, &[])[1..].try_into().unwrap();
    for (op, params) in MACOS_START {
        if !sharing::forwards(op) {
            continue;
        }
        assert!(
            !sharing::shared(op) || bits::has(&named, op) != (op == 0x202f),
            "{op:#06x}: named or not"
        );
        let answer = rig.send(Stack::Guest, op, params);
        assert_eq!(answer.first(), Some(&hci::SUCCESS), "{op:#06x}");
    }
    assert!(rig.r.scanning());
    assert!(rig.r.violations.is_empty(), "{:?}", rig.r.violations);
}
