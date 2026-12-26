//! What `tools/hwsim-leaves.awk` makes of a computer's journal after a sleep, whose words the lines here
//! have: the case of a made-up card goes by it.

#![cfg(unix)]
#![allow(clippy::unwrap_used)]

use std::io::Write;
use std::process::{Command, Stdio};

const JOINS: &str =
    "link the Wi-Fi card is the host's alone again: the host joins a network, or is about to";
const UNKNOWN: &str = "link the Wi-Fi card is the host's alone again: the kernel hasn't said for 10 s what the Wi-Fi card may do";
const BACK: &str = "link the Wi-Fi card is shared with a VM's direct link, on channel 6";
const SLEEPS: &str = "nm manager: sleep: sleep requested (sleeping: no  enabled: yes)";
const WAKES: &str = "nm manager: sleep: wake requested (sleeping: yes  enabled: yes)";
const TRIES: &str = "nm device (wlan0): Activation: starting connection 'mine' (a-number)";
const FAILS: &str = "nm device (wlan0): state change: config -> failed (reason 'ssid-not-found')";
const JOINED: &str = "nm device (wlan0): state change: config -> ip-config (reason 'none')";
const IS_ON: &str = "nm device (wlan0): state change: secondaries -> activated (reason 'none')";

/// As it was seen: the first try is while the link is off, and fails, as the network isn't back.
const GOOD: [(u32, &str); 11] = [
    (4, SLEEPS),
    (66, JOINS),
    (2_099, WAKES),
    (13_999, TRIES),
    (28_115, BACK),
    (39_388, FAILS),
    (42_831, TRIES),
    (42_869, JOINS),
    (42_870, JOINED),
    (42_990, BACK),
    (43_020, IS_ON),
];

/// Whether `lines` are right, and what is said of them.
fn judged(lines: &[(u32, &str)]) -> (bool, String) {
    let mut awk = Command::new("awk")
        .args(["-v", "W=wlan0", "-v", "C=mine", "-f"])
        .arg(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tools/hwsim-leaves.awk"
        ))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut lines = lines.to_vec();
    lines.sort_by_key(|(at, _)| *at);
    let mut to = awk.stdin.take().unwrap();
    for (at, line) in lines {
        writeln!(to, "{at} {line}").unwrap();
    }
    drop(to);
    let got = awk.wait_with_output().unwrap();
    (got.status.success(), String::from_utf8(got.stdout).unwrap())
}

/// [`GOOD`] with `more` lines.
fn with(more: &[(u32, &'static str)]) -> (bool, String) {
    judged(&[&GOOD[..], more].concat())
}

#[test]
fn a_link_that_leaves_for_the_sleep_and_for_the_try_that_gets_through_is_right() {
    let (right, said) = judged(&GOOD);
    assert!(right, "{said}");
    let its = "LEAVES at 66 ms, in the sleep\nLEAVES at 42869 ms, in the try 2\n";
    assert_eq!(said, its);
}

#[test]
fn a_try_that_the_link_was_off_for_already_takes_nothing_off() {
    let (right, said) = judged(&[
        (4, SLEEPS),
        (66, JOINS),
        (2_099, WAKES),
        (3_000, TRIES),
        (3_100, JOINED),
        (3_150, BACK),
        (3_300, IS_ON),
    ]);
    assert!(right && said.lines().count() == 1, "{said}");
    // Unless it is back before the network is joined, and stays.
    let (right, said) = judged(&[
        (4, SLEEPS),
        (66, JOINS),
        (2_099, WAKES),
        (3_000, TRIES),
        (3_050, BACK),
        (3_100, JOINED),
        (3_300, IS_ON),
    ]);
    assert!(!right && said.contains("try 1 got through"), "{said}");
}

#[test]
fn one_more_try_may_take_it_off_once_more() {
    // The first try takes it off too, as it was back before that ended.
    let (right, said) = with(&[(28_200, JOINS), (36_000, BACK)]);
    assert!(right, "{said}");
    assert_eq!(said.lines().count(), 3);
}

#[test]
fn a_leave_for_another_reason_is_wrong_wherever_it_is() {
    // With one try more it is three leaves in three tries.
    let more = [(39_500, TRIES), (39_600, FAILS)];
    for at in [30, 2_500, 30_000, 41_000, 42_840] {
        let (right, said) = with(&[&more[..], &[(at, UNKNOWN)]].concat());
        assert!(
            !right && said.contains("another reason: the kernel"),
            "{said}"
        );
    }
}

#[test]
fn a_leave_in_no_sleep_and_no_try_is_wrong() {
    for at in [2_500, 41_000, 50_000] {
        let (right, said) = with(&[(at, JOINS)]);
        assert!(!right && said.contains("in no sleep and no try"), "{said}");
    }
}

#[test]
fn a_second_leave_in_one_try_or_in_the_sleep_is_wrong() {
    for (back, at) in [(1_000, 1_100), (42_900, 43_000)] {
        let (right, said) = with(&[(back, BACK), (at, JOINS)]);
        assert!(!right && said.contains("once more in the same"), "{said}");
    }
}

#[test]
fn a_join_beside_the_link_and_a_journal_with_no_try_or_no_leave_are_wrong() {
    let without = |line: &str| -> Vec<_> {
        let last = GOOD.iter().rposition(|(_, its)| *its == line).unwrap();
        let mut lines = GOOD.to_vec();
        lines.remove(last);
        lines
    };
    // It may leave a moment after the network was joined, and not at all is wrong.
    let late = |(at, line)| {
        (
            if line == JOINS && at > 100 {
                42_875
            } else {
                at
            },
            line,
        )
    };
    assert!(judged(&GOOD.map(late)).0);
    let (right, said) = judged(&without(JOINS));
    assert!(
        !right && said.contains("try 2 got through with the link on"),
        "{said}"
    );
    for no in [TRIES, JOINS] {
        let lines: Vec<_> = GOOD.into_iter().filter(|(_, line)| *line != no).collect();
        assert!(!judged(&lines).0, "{no}");
    }
    assert!(!judged(&[]).0);
}
