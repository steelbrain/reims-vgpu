use super::super::le::{PAUSE_REFUSED, RESTORE_REFUSED};
use super::{HOLD_STEPS, KEPT_FIRST_KEYS};
use crate::arbiter::{Config, PREEMPTED, SCRIPT_STEPS, Stack};
use crate::hci;
use crate::lists::MAX_LIST;
use crate::rig::Rig;
use crate::virt::{Caps, Peer, rpa};

/// The guest's identity: a static random address.
const GUEST: [u8; 6] = [0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0xcf];
const HOST_RANDOM: [u8; 6] = [0x31, 0x32, 0x33, 0x34, 0x35, 0xc7];
/// Peers on the air.
const KEYBOARD: [u8; 6] = [0xa1, 0xa2, 0xa3, 0xa4, 0xa5, 0xc6];
const PHONE: [u8; 6] = [0xb1, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6];
const WATCH: [u8; 6] = [0xc1, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6];

/// The arbiter made with the guest's identity and `config`'s bounds, over R with `caps`, its
/// init ended, both stacks asking for every LE event.
fn rig_with(config: Config, caps: Caps) -> Rig {
    let config = Config {
        guest_address: Some(GUEST),
        ..config
    };
    let mut rig = Rig::with(config, caps);
    rig.settle();
    assert_eq!(rig.host(0x2001, &[0xff; 8]), vec![0]);
    assert_eq!(rig.send(Stack::Guest, 0x2001, &[0xff; 8]), vec![0]);
    rig
}

/// As [`rig_with`], with the default bounds.
fn rig(caps: Caps) -> Rig {
    rig_with(Config::default(), caps)
}

/// LE Extended Create Connection's parameters: one PHY, the rest the specification's typical.
fn ext_create(policy: u8, own: u8, kind: u8, peer: [u8; 6]) -> Vec<u8> {
    let mut p = vec![policy, own, kind];
    p.extend_from_slice(&peer);
    p.push(0x01);
    p.extend_from_slice(&[
        0x60, 0, 0x60, 0, 0x18, 0, 0x28, 0, 0, 0, 0x48, 0, 0, 0, 0, 0,
    ]);
    p
}

/// LE Set Extended Scan Parameters' for LE 1M.
fn ext_scan(own: u8, policy: u8, active: bool) -> Vec<u8> {
    vec![own, policy, 0x01, u8::from(active), 0x60, 0, 0x30, 0]
}

/// LE Set Scan Parameters'.
fn legacy_scan(own: u8, policy: u8, active: bool) -> Vec<u8> {
    vec![u8::from(active), 0x60, 0, 0x30, 0, own, policy]
}

/// LE Set Extended Advertising Parameters' for connectable set `handle` with `filter`.
fn set_params(handle: u8, filter: u8) -> Vec<u8> {
    let mut p = vec![handle, 0x13, 0x00];
    p.extend_from_slice(&[0xa0, 0, 0, 0xa0, 0, 0, 0x07, 0, 0]);
    p.extend_from_slice(&[0; 6]);
    p.extend_from_slice(&[filter, 0x7f, 1, 0, 1, 0, 0]);
    p
}

/// LE Set Advertising Parameters' for connectable undirected advertising with `filter`.
fn legacy_params(filter: u8) -> Vec<u8> {
    let mut p = vec![0xa0, 0, 0xa0, 0, 0x00, 0, 0];
    p.extend_from_slice(&[0; 6]);
    p.extend_from_slice(&[0x07, filter]);
    p
}

/// An accept list command's parameters for public address `address`.
fn entry(address: [u8; 6]) -> Vec<u8> {
    let mut p = vec![0x00];
    p.extend_from_slice(&address);
    p
}

/// LE Add Device To Resolving List's parameters for public identity `address`, its peer IRK
/// `irk` and no local IRK.
fn resolving(address: [u8; 6], irk: [u8; 16]) -> Vec<u8> {
    let mut p = entry(address);
    p.extend_from_slice(&irk);
    p.extend_from_slice(&[0; 16]);
    p
}

/// How many of `opcode` R took.
fn count(commands: &[u16], opcode: u16) -> usize {
    commands.iter().filter(|&&c| c == opcode).count()
}

/// The commands R took since the `from`th.
fn since(rig: &Rig, from: usize) -> Vec<u16> {
    rig.r.commands[from..].to_vec()
}

/// R5: a stack's write of the filter accept list while the other stack's scan uses it pauses
/// that scan for the write and puts it back: R never refuses the write, the writer gets its
/// success, and the other stack sees nothing but its reports, which go on.
#[test]
fn r5_a_list_write_under_the_other_stacks_scan_pauses_it() {
    let mut rig = rig(Caps::default());
    rig.r.air.peers.push(Peer::connectable(0, KEYBOARD));
    assert_eq!(rig.host(0x2011, &entry(KEYBOARD)), vec![0]);
    assert_eq!(rig.host(0x2041, &ext_scan(0, 1, false)), vec![0]);
    assert_eq!(rig.host(0x2042, &[1, 0, 0, 0, 0, 0]), vec![0]);
    let from = rig.r.commands.len();
    assert_eq!(rig.send(Stack::Guest, 0x2011, &entry(PHONE)), vec![0]);
    assert_eq!(since(&rig, from), vec![0x2042, 0x2011, 0x2042]);
    assert!(rig.r.scanning());
    assert!(rig.host.is_empty(), "{:02x?}", rig.host);
    assert_eq!(rig.a.count(PAUSE_REFUSED) + rig.a.count(RESTORE_REFUSED), 0);
    rig.tick();
    assert_eq!(rig.le_events(Stack::Host).len(), 1, "the keyboard");
    assert!(rig.r.violations.is_empty(), "{:?}", rig.r.violations);
}

/// R5: the writer's own use of a list refuses its write, as its own controller would: the
/// host's filtered scan its accept list write, the guest's accept-list create its own.
#[test]
fn r5_a_list_write_under_the_writers_own_use_is_refused() {
    let mut rig = rig(Caps::default());
    assert_eq!(rig.host(0x2011, &entry(KEYBOARD)), vec![0]);
    assert_eq!(rig.host(0x2041, &ext_scan(0, 1, false)), vec![0]);
    assert_eq!(rig.host(0x2042, &[1, 0, 0, 0, 0, 0]), vec![0]);
    let disallowed = vec![hci::COMMAND_DISALLOWED];
    assert_eq!(rig.host(0x2011, &entry(PHONE)), disallowed);
    let on_its_list = ext_create(1, 0, 0, [0; 6]);
    assert_eq!(rig.send(Stack::Guest, 0x2043, &on_its_list), vec![0]);
    assert_eq!(rig.send(Stack::Guest, 0x2011, &entry(PHONE)), disallowed);
    assert_eq!(count(&rig.r.commands, 0x2011), 1);
}

/// R5: R's advertising that the write's list uses is paused for it too: the host's set
/// filtered by the accept list on R with sets, and its legacy advertising filtered by it on R
/// without.
#[test]
fn r5_a_list_write_pauses_the_other_stacks_filtered_advertising() {
    let mut rig = rig(Caps::default());
    assert_eq!(rig.host(0x2036, &set_params(0, 1)), vec![0, 0]);
    assert_eq!(rig.host(0x2039, &[1, 1, 0, 0, 0, 0]), vec![0]);
    let from = rig.r.commands.len();
    assert_eq!(rig.send(Stack::Guest, 0x2011, &entry(PHONE)), vec![0]);
    assert_eq!(since(&rig, from), vec![0x2039, 0x2011, 0x2039]);
    assert!(rig.r.violations.is_empty(), "{:?}", rig.r.violations);
    let mut rig = rig_with(
        Config::default(),
        Caps {
            extended: false,
            ..Caps::default()
        },
    );
    assert_eq!(rig.host(0x2006, &legacy_params(1)), vec![0]);
    assert_eq!(rig.host(0x200a, &[1]), vec![0]);
    let from = rig.r.commands.len();
    assert_eq!(rig.send(Stack::Guest, 0x2011, &entry(PHONE)), vec![0]);
    assert_eq!(since(&rig, from), vec![0x200a, 0x2011, 0x200a]);
    let disallowed = vec![hci::COMMAND_DISALLOWED];
    assert_eq!(rig.host(0x2011, &entry(KEYBOARD)), disallowed, "its own");
    assert!(rig.r.violations.is_empty(), "{:?}", rig.r.violations);
}

/// A stack's Clear removes from R only the entries it alone holds, one by one, and R's list
/// keeps the other stack's; a Clear by the stack holding all of R's list clears R's.
#[test]
fn a_clear_removes_only_the_entries_the_stack_alone_holds() {
    let mut rig = rig(Caps::default());
    assert_eq!(rig.host(0x2011, &entry(KEYBOARD)), vec![0]);
    for address in [KEYBOARD, PHONE, WATCH] {
        assert_eq!(rig.send(Stack::Guest, 0x2011, &entry(address)), vec![0]);
    }
    assert_eq!(count(&rig.r.commands, 0x2011), 3);
    let from = rig.r.commands.len();
    assert_eq!(rig.send(Stack::Guest, 0x2010, &[]), vec![0]);
    assert_eq!(since(&rig, from), vec![0x2012, 0x2012]);
    assert!(rig.a.accept.holds(Stack::Host, 0, KEYBOARD));
    assert_eq!(rig.a.accept.len(), 1);
    let from = rig.r.commands.len();
    assert_eq!(rig.host(0x2010, &[]), vec![0]);
    assert_eq!(since(&rig, from), vec![0x2010]);
    assert!(rig.a.accept.is_empty());
}

/// The merged list holds R's size and no more, which each stack is told: the entry past it
/// is refused with Memory Capacity Exceeded, as R refuses it, without R; an entry R has takes
/// no room.
#[test]
fn a_merged_list_past_rs_size_refuses_with_memory_capacity_exceeded() {
    let mut rig = rig(Caps {
        accept_list: 2,
        ..Caps::default()
    });
    assert_eq!(rig.host(0x200f, &[]), vec![0, 2]);
    assert_eq!(rig.host(0x2011, &entry(KEYBOARD)), vec![0]);
    assert_eq!(rig.send(Stack::Guest, 0x2011, &entry(PHONE)), vec![0]);
    assert_eq!(rig.send(Stack::Guest, 0x2011, &entry(WATCH)), vec![0x07]);
    assert_eq!(rig.host(0x2011, &entry(PHONE)), vec![0]);
    assert_eq!(count(&rig.r.commands, 0x2011), 2);
    assert_eq!(rig.send(Stack::Guest, 0x2012, &entry(WATCH)), vec![0]);
    assert_eq!(count(&rig.r.commands, 0x2012), 0);
}

/// A stack's plans hold the longest list write, a Clear removing all but one of R's largest
/// list's entries one by one inside its hold ([`SCRIPT_STEPS`]); with less room, the write
/// is refused whole and the lists stay as they were.
#[test]
fn a_clear_of_rs_largest_list_fits_a_stacks_steps() {
    let size = u8::try_from(MAX_LIST).unwrap();
    let mut rig = rig(Caps {
        accept_list: size,
        ..Caps::default()
    });
    assert_eq!(rig.host(0x2011, &entry(KEYBOARD)), vec![0]);
    for n in 1..MAX_LIST {
        let address = [u8::try_from(n).unwrap(), 0, 0, 0, 0, 0xc0];
        assert_eq!(rig.send(Stack::Guest, 0x2011, &entry(address)), vec![0]);
    }
    assert_eq!(rig.a.accept.len(), MAX_LIST);
    let steps = Config::default().script_steps;
    assert_eq!(steps, SCRIPT_STEPS);
    assert!(MAX_LIST - 1 + HOLD_STEPS <= steps);
    assert_eq!(rig.host(0x2041, &ext_scan(0, 1, false)), vec![0]);
    assert_eq!(rig.host(0x2042, &[1, 0, 0, 0, 0, 0]), vec![0]);
    let from = rig.r.commands.len();
    assert_eq!(rig.send(Stack::Guest, 0x2010, &[]), vec![0]);
    let removed = since(&rig, from);
    assert_eq!(count(&removed, 0x2012), MAX_LIST - 1);
    assert_eq!(removed.len(), MAX_LIST + 1, "inside the scan's pause");
    assert_eq!(rig.a.accept.len(), 1);
    assert!(rig.r.violations.is_empty(), "{:?}", rig.r.violations);
    let config = Config {
        script_steps: HOLD_STEPS + 1,
        ..Config::default()
    };
    let mut rig = rig_with(config, Caps::default());
    assert_eq!(rig.host(0x2011, &entry(KEYBOARD)), vec![0]);
    for address in [PHONE, WATCH] {
        assert_eq!(rig.send(Stack::Guest, 0x2011, &entry(address)), vec![0]);
    }
    let refused = rig.send(Stack::Guest, 0x2010, &[]);
    assert_eq!(refused, vec![hci::COMMAND_DISALLOWED]);
    assert_eq!(
        rig.a.count("a plan of G's past its steps' room, refused"),
        1
    );
    assert!(rig.a.accept.holds(Stack::Guest, 0, PHONE));
    assert_eq!(rig.send(Stack::Guest, 0x2012, &entry(PHONE)), vec![0]);
    assert_eq!(count(&rig.r.commands, 0x2012), 1, "R had it still");
}

/// A resolving entry the second stack adds for a peer with other keys keeps the first
/// stack's, as R has one entry for a peer: answered at once, and counted. A stack reads the
/// resolvable addresses of its own entries only.
#[test]
fn a_shared_resolving_entry_keeps_the_first_stacks_keys() {
    let mut rig = rig(Caps::default());
    assert_eq!(rig.host(0x2027, &resolving(PHONE, [1; 16])), vec![0]);
    let other_keys = resolving(PHONE, [2; 16]);
    assert_eq!(rig.send(Stack::Guest, 0x2027, &other_keys), vec![0]);
    assert_eq!(count(&rig.r.commands, 0x2027), 1);
    assert_eq!(rig.a.count(KEPT_FIRST_KEYS), 1);
    assert_eq!(
        rig.send(Stack::Guest, 0x2027, &other_keys),
        vec![0x12],
        "its own again"
    );
    let mut first_keys = vec![0];
    first_keys.extend_from_slice(&rpa(&[1; 16]));
    assert_eq!(rig.send(Stack::Guest, 0x202b, &entry(PHONE)), first_keys);
    let unknown = rig.send(Stack::Guest, 0x202b, &entry(WATCH));
    assert_eq!(unknown, vec![hci::UNKNOWN_CONNECTION]);
    assert_eq!(rig.host(0x2028, &entry(PHONE)), vec![0]);
    assert_eq!(
        count(&rig.r.commands, 0x2028),
        0,
        "the guest holds it still"
    );
}

/// R6, a divergence kept: address resolution is on in R while either stack has it on, so the
/// guest, which turned it off, hears the host's bonded phone by its identity, not the
/// resolvable private address it advertises with; R's resolution goes off with the last
/// stack's.
#[test]
fn r6_a_stack_with_resolution_off_hears_the_other_stacks_identities() {
    let mut rig = rig(Caps::default());
    let irk = [7u8; 16];
    rig.r.air.peers.push(Peer::connectable(1, rpa(&irk)));
    assert_eq!(rig.host(0x2027, &resolving(PHONE, irk)), vec![0]);
    let from = count(&rig.r.commands, 0x202d);
    assert_eq!(rig.host(0x202d, &[1]), vec![0]);
    assert_eq!(rig.send(Stack::Guest, 0x202d, &[1]), vec![0]);
    assert_eq!(rig.send(Stack::Guest, 0x202d, &[0]), vec![0]);
    assert_eq!(count(&rig.r.commands, 0x202d), from + 1, "R's stays on");
    let guest_scan = legacy_scan(0, 0, false);
    assert_eq!(rig.send(Stack::Guest, 0x200b, &guest_scan), vec![0]);
    assert_eq!(rig.send(Stack::Guest, 0x200c, &[1, 0]), vec![0]);
    rig.tick();
    let heard = rig.le_events(Stack::Guest);
    assert_eq!(heard.len(), 1, "{heard:02x?}");
    assert_eq!(
        (heard[0][0], heard[0][3]),
        (0x02, 0x02),
        "a public identity"
    );
    assert_eq!(&heard[0][4..10], &PHONE);
    assert_eq!(rig.send(Stack::Guest, 0x200c, &[0, 0]), vec![0]);
    assert_eq!(rig.host(0x202d, &[0]), vec![0]);
    assert_eq!(count(&rig.r.commands, 0x202d), from + 2);
    assert_eq!(rig.send(Stack::Guest, 0x200c, &[1, 0]), vec![0]);
    rig.tick();
    let heard = rig.le_events(Stack::Guest);
    assert_eq!(heard[0][3], 0x01);
    assert_eq!(&heard[0][4..10], &rpa(&irk));
    assert!(rig.r.violations.is_empty(), "{:?}", rig.r.violations);
}

/// A resolving list write while R's resolution is on holds everything R does with it: the
/// guest's create on R is cancelled for the write and made again after, its stack seeing
/// only its connection.
#[test]
fn a_resolving_write_with_resolution_on_holds_the_create_on_r() {
    let mut rig = rig(Caps::default());
    assert_eq!(rig.host(0x202d, &[1]), vec![0]);
    let toward_phone = ext_create(0, 0, 0, PHONE);
    assert_eq!(rig.send(Stack::Guest, 0x2043, &toward_phone), vec![0]);
    assert!(rig.r.creating());
    let from = rig.r.commands.len();
    assert_eq!(rig.host(0x2027, &resolving(KEYBOARD, [1; 16])), vec![0]);
    assert_eq!(since(&rig, from), vec![0x200e, 0x2027, 0x2005, 0x2043]);
    assert_eq!(rig.a.count(PREEMPTED), 1);
    assert!(rig.le_events(Stack::Guest).is_empty());
    rig.r.air.peers.push(Peer::connectable(0, PHONE));
    rig.tick();
    let guest = rig.le_events(Stack::Guest);
    assert_eq!(guest.len(), 1, "{guest:02x?}");
    assert_eq!((guest[0][0], guest[0][1]), (0x29, 0));
    assert!(rig.r.violations.is_empty(), "{:?}", rig.r.violations);
}

/// The host's LE Set Random Address while R scans for the guest alone pauses that scan for
/// it; while the host's own scan runs, R's own refusal is the host's, as from its controller.
#[test]
fn the_hosts_random_address_pauses_rs_scan_for_the_guest() {
    let mut rig = rig(Caps::default());
    let passive = ext_scan(0, 0, false);
    assert_eq!(rig.send(Stack::Guest, 0x2041, &passive), vec![0]);
    let on = [1, 0, 0, 0, 0, 0];
    assert_eq!(rig.send(Stack::Guest, 0x2042, &on), vec![0]);
    let from = rig.r.commands.len();
    assert_eq!(rig.host(0x2005, &HOST_RANDOM), vec![0]);
    assert_eq!(since(&rig, from), vec![0x2042, 0x2005, 0x2042]);
    assert!(rig.r.scanning());
    assert!(rig.guest.is_empty(), "{:02x?}", rig.guest);
    assert_eq!(rig.host(0x2041, &passive), vec![0]);
    assert_eq!(rig.host(0x2042, &on), vec![0]);
    let from = rig.r.commands.len();
    let refused = rig.host(0x2005, &HOST_RANDOM);
    assert_eq!(refused, vec![hci::COMMAND_DISALLOWED]);
    assert_eq!(since(&rig, from), vec![0x2005], "R's own refusal");
}
