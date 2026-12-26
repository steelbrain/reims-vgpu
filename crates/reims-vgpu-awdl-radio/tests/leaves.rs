//! What the cases of a made-up card go by: `tools/hwsim-leaves.awk` of a computer's journal after a
//! sleep, and `tools/hwsim-stopped.awk` of the kernel's trace of its Wi-Fi, whose words the lines here
//! have.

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

/// What the script named `name` says of `text`, with each of `given` set, and whether it is right.
fn says(name: &str, given: &[&str], text: &str) -> (bool, String) {
    // As they run, not as they were built: an archive of the tests runs in another directory.
    let crate_dir = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    let mut awk = Command::new("awk")
        .args(given.iter().flat_map(|one| ["-v", one]))
        .arg("-f")
        .arg(format!("{crate_dir}/tools/{name}"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut to = awk.stdin.take().unwrap();
    to.write_all(text.as_bytes()).unwrap();
    drop(to);
    let got = awk.wait_with_output().unwrap();
    (got.status.success(), String::from_utf8(got.stdout).unwrap())
}

/// Whether `lines` are right, and what is said of them.
fn judged(lines: &[(u32, &str)]) -> (bool, String) {
    let mut lines = lines.to_vec();
    lines.sort_by_key(|(at, _)| *at);
    let lines: Vec<_> = lines.iter().map(|(at, l)| format!("{at} {l}\n")).collect();
    says("hwsim-leaves.awk", &["W=wlan0", "C=mine"], &lines.concat())
}

/// When a group owner stopped, in ms from the 10 s on that the trace's own clock has at the time asked
/// for. Each of `lines` is a task, a ms and the kernel's words.
fn stopped(lines: &[(&str, u32, &str)]) -> Option<u32> {
    let line = |(task, ms, words): &(&str, u32, &str)| {
        format!(
            "{task:>22} [002] ..... {}.{:03}000: {words}\n",
            10 + ms / 1000,
            ms % 1000
        )
    };
    let mark = "tracing_mark_write: mark 1700000000000000000";
    let mark = line(&("bash-1", 0, mark));
    let text = [mark, lines.iter().map(line).collect()].concat();
    let given = ["T=1700000000000", "P=phy0", "O=rvg-awdl0"];
    let (right, said) = says("hwsim-stopped.awk", &given, &text);
    assert!(right);
    let at = said.strip_prefix("1700000")?;
    at.parse().ok()
}

const STOPS: &str = "rdev_stop_ap: phy0, netdev:rvg-awdl0(9), link_id: 0";
const DID: &str = "rdev_return_int: phy0, returned: 0";

#[test]
fn a_group_owner_stopped_as_the_card_said_so_to_the_task_that_asked() {
    let (its, other) = ("reims vgpu-awdl-77", "wpa_supplicant-78");
    let good = [(its, 20, STOPS), (its, 31, DID)];
    assert_eq!(stopped(&good), Some(31));
    // It failed, and the kernel stops it with the interface.
    let busy = "rdev_return_int: phy0, returned: -16";
    let late = [(its, 20, STOPS), (its, 21, busy), (its, 30, DID)];
    assert_eq!(stopped(&late), None);
    let late = [&late[..], &[(its, 300, STOPS), (its, 310, DID)]].concat();
    assert_eq!(stopped(&late), Some(310));
    // Other answers, and another's stop.
    let between = [
        (its, 20, STOPS),
        (other, 22, DID),
        (its, 23, "rdev_return_int: phy1, returned: 0"),
        (its, 31, DID),
    ];
    assert_eq!(stopped(&between), Some(31));
    for words in [
        "rdev_stop_ap: phy0, netdev:rvg-awdl01(9), link_id: 0",
        "rdev_stop_ap: phy1, netdev:rvg-awdl0(9), link_id: 0",
    ] {
        assert_eq!(stopped(&[(its, 20, words), (its, 31, DID)]), None);
    }
    assert_eq!(stopped(&[(its, 20, STOPS)]), None);
}

#[test]
fn a_trace_that_lost_something_or_is_of_before_says_nothing() {
    let its = "reims vgpu-awdl-77";
    let given = ["T=1700000000000", "P=phy0", "O=rvg-awdl0"];
    let text = |ns: &str, lost: &str| {
        format!(
            "bash-1 [001] ..... 10.000000: tracing_mark_write: mark {ns}\n{lost}\
             {its} [002] ..... 10.020000: {STOPS}\n{its} [002] ..... 10.031000: {DID}\n"
        )
    };
    let of = |ns, lost| says("hwsim-stopped.awk", &given, &text(ns, lost)).1;
    assert_eq!(of("1700000000000000000", ""), "1700000000031");
    assert_eq!(of("1700000000000000000", "CPU:2 [LOST 12 EVENTS]\n"), "");
    assert_eq!(of("1699999999000000000", ""), "");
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
