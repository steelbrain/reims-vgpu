use super::{
    CREATE, DEFAULT_MASK, ENHANCED, EXT_CREATE, LEGACY, V2, allows, create_on_r, failure, for_mask,
    policy_and_own,
};
use crate::hci::Command;

/// A v2 completion: status 0, handle 0x0040, peripheral, peer type 0x02 (a resolved identity),
/// peer, local and peer private addresses, interval, latency, timeout, clock accuracy, set 3,
/// sync handle none.
fn v2() -> Vec<u8> {
    let mut p = vec![V2, 0x00, 0x40, 0x00, 0x01, 0x02];
    p.extend_from_slice(&[1, 2, 3, 4, 5, 6]);
    p.extend_from_slice(&[7; 6]);
    p.extend_from_slice(&[8; 6]);
    p.extend_from_slice(&[0x18, 0x00, 0x00, 0x00, 0x48, 0x00, 0x00]);
    p.extend_from_slice(&[0x03, 0xff, 0xff]);
    p
}

/// Each stack gets the highest form its mask allows, at most R's: v2 as it is, v1 without the
/// set, the legacy form without the private addresses and with a public-or-random peer type.
#[test]
fn completions_come_in_the_form_each_mask_asks_for() {
    let all = u64::MAX;
    assert_eq!(for_mask(all, &v2()), Some(v2()));
    let enhanced = for_mask(DEFAULT_MASK | (1 << 9), &v2()).unwrap();
    assert_eq!(enhanced.len(), 31);
    assert_eq!(enhanced[0], ENHANCED);
    assert_eq!(&enhanced[1..], &v2()[1..31]);
    let legacy = for_mask(DEFAULT_MASK, &v2()).unwrap();
    assert_eq!(legacy.len(), 19);
    assert_eq!(legacy[0], LEGACY);
    assert_eq!(&legacy[1..5], &[0x00, 0x40, 0x00, 0x01]);
    assert_eq!(legacy[5], 0x00, "a resolved public identity is public");
    assert_eq!(&legacy[6..12], &[1, 2, 3, 4, 5, 6]);
    assert_eq!(&legacy[12..], &[0x18, 0x00, 0x00, 0x00, 0x48, 0x00, 0x00]);
    // Never a higher form than R's, and nothing where the mask allows no form.
    assert_eq!(for_mask(all, &legacy), Some(legacy.clone()));
    assert_eq!(for_mask(0, &v2()), None);
}

/// Any other LE event goes only where the stack's mask has its bit.
#[test]
fn other_le_events_go_by_the_mask() {
    let terminated = [0x12, 0x00, 0x01, 0x40, 0x00, 0x00];
    assert_eq!(for_mask(DEFAULT_MASK, &terminated), None);
    assert_eq!(
        for_mask(DEFAULT_MASK | (1 << 17), &terminated),
        Some(terminated.to_vec())
    );
    assert!(allows(DEFAULT_MASK, 0x01));
    assert!(!allows(DEFAULT_MASK, 0x00));
    assert!(!allows(u64::MAX, 0x41), "past the mask's 64 bits");
}

/// A create's failed completion comes in the form each mask asks for, its status kept and no
/// link named.
#[test]
fn a_failed_create_completes_in_each_masks_form() {
    let v2 = failure(0x02);
    assert_eq!((v2.len(), v2[0], v2[1], v2[31]), (34, V2, 0x02, 0xff));
    let legacy = for_mask(DEFAULT_MASK, &v2).unwrap();
    assert_eq!((legacy.len(), legacy[0], legacy[1]), (19, LEGACY, 0x02));
}

/// A create goes onto R in R's family: the legacy command's parameters carried into the
/// extended one's 1M PHY and back, each with its own address type where the arbiter sets it.
#[test]
fn creates_carry_onto_rs_family() {
    let mut legacy = vec![0x60, 0, 0x30, 0, 0x00, 0x01];
    legacy.extend_from_slice(&[1, 2, 3, 4, 5, 6]);
    legacy.push(0x00);
    legacy.extend_from_slice(&[0x18, 0, 0x28, 0, 0, 0, 0x48, 0, 0, 0, 0, 0]);
    let c = Command {
        opcode: CREATE,
        params: legacy.clone(),
    };
    let ext = create_on_r(true, &c, Some(0x01));
    assert_eq!(ext.opcode, EXT_CREATE);
    assert_eq!(ext.params.len(), 26);
    let head = [0x00, 0x01, 0x01, 1, 2, 3, 4, 5, 6, 0x01];
    assert_eq!(&ext.params[..10], &head);
    assert_eq!(&ext.params[10..14], &[0x60, 0, 0x30, 0]);
    assert_eq!(&ext.params[14..], &legacy[13..]);
    assert_eq!(policy_and_own(&ext), (0x00, 0x01));
    let back = create_on_r(false, &ext, None);
    let mut want = legacy;
    want[12] = 0x01;
    assert_eq!((back.opcode, back.params), (CREATE, want));
    let same = create_on_r(false, &c, None);
    assert_eq!(same, c, "the family R takes, as it is");
    assert_eq!(policy_and_own(&c), (0x00, 0x00));
}
