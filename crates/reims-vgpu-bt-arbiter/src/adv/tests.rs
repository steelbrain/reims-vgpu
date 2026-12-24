use super::{
    INVALID, LEGACY, NO_ROOM, Onto, Sets, UNKNOWN_SET, legacy_data, legacy_params, onto_r,
};
use crate::arbiter::Stack;
use crate::hci::Command;

/// The map holds at most R's sets and each stack at most its share: past either, no set is
/// made and the stack's parameters get Memory Capacity Exceeded.
#[test]
fn sets_past_r_or_the_share_are_refused() {
    let mut sets = Sets::new(3);
    assert_eq!(sets.make(Stack::Host, 0x05, 1), Some(0));
    assert_eq!(
        sets.make(Stack::Host, 0x05, 1),
        Some(0),
        "the same set again"
    );
    assert_eq!(
        sets.make(Stack::Host, 0x06, 1),
        None,
        "past the host's share"
    );
    assert_eq!(sets.make(Stack::Guest, 0x05, 9), Some(1));
    assert_eq!(sets.make(Stack::Guest, 0x01, 9), Some(2));
    assert_eq!(sets.make(Stack::Guest, 0x02, 9), None, "past R's sets");
    assert_eq!(sets.len(), 3);
    let params = Command {
        opcode: 0x2036,
        params: vec![0x07; 25],
    };
    assert_eq!(
        onto_r(&mut sets, Stack::Guest, 9, &params),
        Onto::Answer(NO_ROOM)
    );
    assert_eq!(sets.owner(1), Some((Stack::Guest, 0x05)));
    assert_eq!(sets.remove(Stack::Guest, 0x05), Some(1));
    assert_eq!(
        sets.make(Stack::Guest, 0x02, 9),
        Some(1),
        "a removed set is free"
    );
}

/// A stack's commands reach R under R's handles, never another stack's; disabling every set
/// disables the stack's own; Clear removes the stack's own.
#[test]
fn commands_go_onto_r_handles_of_the_stacks_own_sets() {
    let mut sets = Sets::new(4);
    let c = |opcode: u16, params: &[u8]| Command {
        opcode,
        params: params.to_vec(),
    };
    let mut params = vec![0x00; 25];
    assert_eq!(
        onto_r(&mut sets, Stack::Host, 1, &c(0x2036, &params)),
        Onto::Send(c(0x2036, &params))
    );
    params[0] = 0x00;
    let Onto::Send(sent) = onto_r(&mut sets, Stack::Guest, 3, &c(0x2036, &params)) else {
        panic!("the guest's set is made");
    };
    assert_eq!(sent.params[0], 1);
    assert_eq!(
        onto_r(&mut sets, Stack::Guest, 3, &c(0x2037, &[0x00, 3, 1, 0])),
        Onto::Send(c(0x2037, &[0x01, 3, 1, 0]))
    );
    assert_eq!(
        onto_r(&mut sets, Stack::Guest, 3, &c(0x2037, &[0x09, 3, 1, 0])),
        Onto::Answer(UNKNOWN_SET)
    );
    assert_eq!(
        onto_r(
            &mut sets,
            Stack::Guest,
            3,
            &c(0x2039, &[1, 1, 0x00, 0, 0, 0])
        ),
        Onto::Send(c(0x2039, &[1, 1, 0x01, 0, 0, 0]))
    );
    assert_eq!(
        onto_r(&mut sets, Stack::Guest, 3, &c(0x2039, &[0, 0])),
        Onto::Send(c(0x2039, &[0, 1, 0x01, 0, 0, 0]))
    );
    assert_eq!(
        onto_r(&mut sets, Stack::Guest, 3, &c(0x203d, &[])),
        Onto::Clear(vec![1])
    );
    assert_eq!(
        onto_r(&mut sets, Stack::Host, 1, &c(0x203d, &[])),
        Onto::Clear(vec![0])
    );
    // An Enable whose sets are not as many as it says is no command.
    for wrong in [&[1, 1][..], &[1, 2, 0x00, 0, 0, 0], &[0, 0, 0x00, 0, 0, 0]] {
        assert_eq!(
            onto_r(&mut sets, Stack::Guest, 3, &c(0x2039, wrong)),
            Onto::Answer(INVALID)
        );
    }
    let empty = &mut Sets::new(2);
    assert_eq!(
        onto_r(empty, Stack::Guest, 1, &c(0x2039, &[0, 0])),
        Onto::Answer(0)
    );
}

/// Legacy advertising's commands carry onto an extended set: the type's event properties, the
/// intervals widened, the data as one complete fragment.
#[test]
fn legacy_advertising_carries_onto_a_set() {
    let mut p = vec![0x20, 0x00, 0x40, 0x00, 0x00, 0x01, 0x00];
    p.extend_from_slice(&[1, 2, 3, 4, 5, 6]);
    p.extend_from_slice(&[0x07, 0x00]);
    let ext = legacy_params(9, &p).unwrap();
    assert_eq!(ext.len(), 25);
    assert_eq!(
        &ext[..9],
        &[9, 0x13, 0x00, 0x20, 0x00, 0x00, 0x40, 0x00, 0x00]
    );
    assert_eq!(ext[9], 0x07, "channel map");
    assert_eq!(ext[10], 0x01, "own address type");
    assert_eq!(&ext[12..18], &[1, 2, 3, 4, 5, 6]);
    p[4] = 0x09;
    assert_eq!(legacy_params(9, &p), None, "no such type");
    assert_eq!(
        legacy_data(9, &[3, 0xaa, 0xbb, 0xcc, 0, 0]),
        vec![9, 0x03, 0x01, 3, 0xaa, 0xbb, 0xcc]
    );
    assert_eq!(legacy_data(9, &[200]).len(), 4 + 31, "at most 31 bytes");
}

/// A set is off until R takes its Enable, and its stack's sets are on while one of them is.
#[test]
fn sets_are_on_as_r_last_said() {
    let mut sets = Sets::new(3);
    let host = sets.make(Stack::Host, 0, 1).unwrap();
    let guest = sets.make(Stack::Guest, 0, 2).unwrap();
    assert!(!sets.enabled(guest) && !sets.any_enabled(Stack::Guest));
    sets.set_enabled(guest, true);
    assert!(sets.enabled(guest) && sets.any_enabled(Stack::Guest));
    assert!(!sets.any_enabled(Stack::Host) && !sets.enabled(host));
    sets.set_enabled(guest, false);
    assert!(!sets.any_enabled(Stack::Guest));
    sets.set_enabled(9, true);
    assert_eq!(sets.len(), 2, "no set of R's unknown handle");
}

/// A handle past the range a command may name never reaches R: the guest's legacy advertising's
/// set, which the arbiter made, is not the guest's to name.
#[test]
fn handles_past_0xef_never_reach_r() {
    let mut sets = Sets::new(4);
    assert_eq!(sets.make(Stack::Guest, LEGACY, 3), Some(0));
    let c = |opcode: u16, params: &[u8]| Command {
        opcode,
        params: params.to_vec(),
    };
    let mut params = vec![0x00; 25];
    params[0] = LEGACY;
    let made = onto_r(&mut sets, Stack::Guest, 3, &c(0x2036, &params));
    assert_eq!(made, Onto::Answer(INVALID));
    let data = onto_r(&mut sets, Stack::Guest, 3, &c(0x2037, &[LEGACY, 3, 1, 0]));
    assert_eq!(data, Onto::Answer(UNKNOWN_SET));
    let enable = c(0x2039, &[1, 1, LEGACY, 0, 0, 0]);
    let enable = onto_r(&mut sets, Stack::Guest, 3, &enable);
    assert_eq!(enable, Onto::Answer(UNKNOWN_SET));
    assert_eq!(sets.len(), 1);
}
