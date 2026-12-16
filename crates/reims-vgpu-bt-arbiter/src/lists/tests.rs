use super::{FULL, Holders, List, MAX_LIST, Write, irks, key};
use crate::arbiter::Stack;
use crate::hci;

const KEYBOARD: (u8, [u8; 6]) = (0, [1; 6]);
const PHONE: (u8, [u8; 6]) = (1, [2; 6]);
const WATCH: (u8, [u8; 6]) = (0, [3; 6]);

/// The keys `n` gives, a peer IRK of `n` and a local one of zero.
fn keys(n: u8) -> [u8; 32] {
    let mut k = [0u8; 32];
    k[..16].fill(n);
    k
}

/// An entry is one entry on R however many stacks hold it: the second stack's add is answered
/// at once, and R removes the entry only when its last holder does.
#[test]
fn an_entry_both_stacks_hold_goes_from_r_with_its_last_holder() {
    let mut list = List::new(false, 8);
    assert_eq!(
        list.add(Stack::Host, KEYBOARD, [0; 32]),
        (Write::Send, false)
    );
    let both = (Write::Answer(hci::SUCCESS), false);
    assert_eq!(list.add(Stack::Guest, KEYBOARD, [0; 32]), both);
    let holders = Holders {
        host: true,
        guest: true,
    };
    assert_eq!(list.get(&KEYBOARD).map(|e| e.holders), Some(holders));
    assert_eq!(list.len(), 1);
    assert_eq!(
        list.remove(Stack::Host, KEYBOARD),
        Write::Answer(hci::SUCCESS)
    );
    assert!(list.holds(Stack::Guest, 0, [1; 6]) && !list.holds(Stack::Host, 0, [1; 6]));
    assert_eq!(list.remove(Stack::Guest, KEYBOARD), Write::Send);
    assert!(list.is_empty());
}

/// Each list answers a stack's repeated add and its remove of what it does not hold as R's own
/// list would: the accept list with success, the resolving list with its refusals.
#[test]
fn repeats_and_absent_entries_are_answered_as_each_list_answers_them() {
    let mut accept = List::new(false, 8);
    let mut resolving = List::new(true, 8);
    for list in [&mut accept, &mut resolving] {
        assert_eq!(list.add(Stack::Guest, PHONE, keys(1)).0, Write::Send);
    }
    let again = accept.add(Stack::Guest, PHONE, keys(1)).0;
    assert_eq!(again, Write::Answer(hci::SUCCESS));
    let again = resolving.add(Stack::Guest, PHONE, keys(1)).0;
    assert_eq!(again, Write::Answer(hci::INVALID_PARAMETERS));
    let absent = accept.remove(Stack::Host, PHONE);
    assert_eq!(
        absent,
        Write::Answer(hci::SUCCESS),
        "the guest's, not the host's"
    );
    let absent = resolving.remove(Stack::Host, WATCH);
    assert_eq!(absent, Write::Answer(hci::UNKNOWN_CONNECTION));
    assert_eq!((accept.len(), resolving.len()), (1, 1));
}

/// A stack's Clear touches only what it holds: R clears its own list where the stack held all
/// of it, removes the stack's sole entries where the other stack holds some, and is not asked at
/// all where every entry of the stack's is shared.
#[test]
fn a_clear_names_the_entries_the_stack_alone_held() {
    let mut list = List::new(false, 8);
    list.add(Stack::Host, KEYBOARD, [0; 32]);
    list.add(Stack::Guest, KEYBOARD, [0; 32]);
    list.add(Stack::Guest, PHONE, [0; 32]);
    list.add(Stack::Host, WATCH, [0; 32]);
    assert_eq!(
        (list.held_by(Stack::Guest), list.held_by(Stack::Host)),
        (2, 2)
    );
    assert_eq!(list.clear(Stack::Guest), Write::Clear(vec![PHONE]));
    assert!(list.holds(Stack::Host, 0, [1; 6]) && !list.any(Stack::Guest));
    assert_eq!(list.len(), 2);
    assert_eq!(
        list.clear(Stack::Guest),
        Write::Answer(hci::SUCCESS),
        "nothing held"
    );
    list.add(Stack::Guest, WATCH, [0; 32]);
    assert_eq!(
        list.clear(Stack::Guest),
        Write::Answer(hci::SUCCESS),
        "all shared"
    );
    assert_eq!(list.clear(Stack::Host), Write::Send, "R's list empties");
    assert!(list.is_empty());
}

/// The merged list holds R's size and no more: the entry past it is refused with Memory
/// Capacity Exceeded, as R refuses it, and a refused add leaves nothing behind.
#[test]
fn a_list_holds_rs_size_and_no_more() {
    let mut list = List::new(false, 2);
    assert_eq!(list.capacity(), 2);
    list.add(Stack::Host, KEYBOARD, [0; 32]);
    list.add(Stack::Guest, PHONE, [0; 32]);
    assert_eq!(
        list.add(Stack::Guest, WATCH, [0; 32]),
        (Write::Answer(FULL), false)
    );
    assert_eq!(list.len(), 2);
    assert!(!list.holds(Stack::Guest, 0, [3; 6]));
    let shared = list.add(Stack::Guest, KEYBOARD, [0; 32]).0;
    assert_eq!(
        shared,
        Write::Answer(hci::SUCCESS),
        "an entry R has takes no room"
    );
    list.refused(Stack::Host, KEYBOARD);
    list.refused(Stack::Guest, KEYBOARD);
    assert_eq!(list.len(), 1, "R refused it for both");
    let largest = List::new(true, u8::MAX);
    assert_eq!(largest.capacity(), MAX_LIST);
}

/// A resolving entry the second stack adds with other keys keeps the first stack's, and says
/// so; with the same keys it says nothing.
#[test]
fn a_second_holders_other_keys_are_not_taken() {
    let mut list = List::new(true, 8);
    list.add(Stack::Host, PHONE, keys(1));
    let differs = list.add(Stack::Guest, PHONE, keys(2));
    assert_eq!(differs, (Write::Answer(hci::SUCCESS), true));
    assert_eq!(list.get(&PHONE).map(|e| e.irks), Some(keys(1)));
    list.add(Stack::Host, WATCH, keys(3));
    assert!(!list.add(Stack::Guest, WATCH, keys(3)).1);
    let mut accept = List::new(false, 8);
    accept.add(Stack::Host, PHONE, [0; 32]);
    assert!(!accept.add(Stack::Guest, PHONE, keys(9)).1, "no keys");
}

/// A command's key and IRKs are read where the command carries them, and an advertiser's
/// identity type matches its entry's public or random type.
#[test]
fn keys_and_irks_are_read_from_the_commands_parameters() {
    let mut params = vec![0x01, 6, 5, 4, 3, 2, 1];
    params.extend_from_slice(&keys(7));
    assert_eq!(key(&params), (1, [6, 5, 4, 3, 2, 1]));
    assert_eq!(irks(&params), keys(7));
    assert_eq!(key(&[0x00]), (0, [0; 6]), "cut short");
    let mut list = List::new(false, 8);
    list.add(Stack::Guest, (1, [6, 5, 4, 3, 2, 1]), [0; 32]);
    list.add(Stack::Host, (0xff, [0; 6]), [0; 32]);
    assert!(
        list.holds(Stack::Guest, 0x03, [6, 5, 4, 3, 2, 1]),
        "a random identity"
    );
    assert!(!list.holds(Stack::Guest, 0x02, [6, 5, 4, 3, 2, 1]));
    assert!(
        list.holds(Stack::Host, 0xff, [0; 6]),
        "anonymous advertisers"
    );
}
