//! The GPU check's own tests: what a line says of right, wrong and missing words, and every check
//! on the test host's device, right as it is, and wrong by its line with any one word altered.

use super::{Check, Expected, Near, NoWords, Read, checks, run_on, verdict};
use crate::graphics::gpu_check::gpu::Gpu;

fn read(way: &str, expected: &[u32], got: &[u32]) -> Read {
    Read::new(way, expected.to_vec(), got.to_vec())
}

#[test]
fn a_line_says_where_the_first_wrong_word_is_and_which_ways_are_right() {
    assert_eq!(verdict(&[read("", &[1, 2], &[1, 2])]), "right");
    assert_eq!(
        verdict(&[
            read("sampled", &[1, 2, 3], &[1, 7, 9]),
            read("copied out", &[1], &[1]),
        ]),
        "wrong: sampled: 2 of 3 words, first at 1: expected 0x00000002, got 0x00000007; \
         right: copied out"
    );
    assert_eq!(
        verdict(&[read("", &[1, 2], &[1])]),
        "wrong: 1 of 2 words, first at 1: expected 0x00000002, got nothing"
    );
}

/// A half is right a few units in the last place off, and wrong further off, and as a NaN or an
/// infinity, which no distance from a number is near.
#[test]
fn a_half_is_right_near_its_number_and_wrong_far_from_it() {
    let one = |got: u16| Read::halves("glow", vec![Near::new(1.0, 4.0, 1.0)], vec![got]);
    // 1 itself, 1 plus and minus four of a half's units there, and the first past them.
    for (right, half) in [
        (true, 0x3c00),
        (true, 0x3c04),
        (false, 0x3c05),
        (true, 0x3bf8),
        (false, 0x3bf7),
        // The infinities, a NaN, -1 and 0.
        (false, 0x7c00),
        (false, 0xfc00),
        (false, 0x7e00),
        (false, 0xbc00),
        (false, 0x0000),
    ] {
        assert_eq!(one(half).right(), Some(right), "{half:#06x}");
    }
    assert_eq!(
        verdict(&[one(0x7e00), one(0x3c00)]),
        "wrong: glow: 1 of 1 halves, first at 0: expected 1.000000 within 0.003967, \
         got NaN (0x7e00); right: glow"
    );
    // A product of nearly nothing may be 0, and one worked out from large numbers is as far off
    // as they are.
    assert!(Near::new(0.000_05, 4.0, 0.000_05).holds(0));
    assert!(Near::new(0.0, 4.0, 8.0).holds(0x2800));
    assert!(!Near::new(0.0, 4.0, 1.0).holds(0x3400));
}

#[test]
fn a_line_tells_what_did_not_run_from_what_failed() {
    let none = |way, why| Read::none(way, why);
    assert_eq!(
        verdict(&[none("", NoWords::from("no such format"))]),
        "not run: no such format"
    );
    assert_eq!(
        verdict(&[
            read("a", &[1], &[1]),
            none("b", NoWords::from("no such format")),
        ]),
        "right; not run: b: no such format"
    );
    let failed = none(
        "",
        NoWords::Failed("the GPU's work failed: lost".to_owned()),
    );
    assert_eq!(failed.right(), Some(false));
    assert_eq!(
        verdict(&[failed]),
        "wrong: failed: the GPU's work failed: lost"
    );
    // The library's own check of where pictures land says its answer itself.
    let landing = none("", NoWords::Wrong("a surface's images wrong".to_owned()));
    assert_eq!(landing.right(), Some(false));
    assert_eq!(verdict(&[landing]), "wrong: a surface's images wrong");
    // A note is said whatever the answers, and is none.
    let note = || Read::note("c", "at 0x10".to_owned());
    assert_eq!(note().right(), None);
    assert_eq!(
        verdict(&[read("a", &[1], &[1]), note()]),
        "right; c: at 0x10"
    );
    assert_eq!(
        verdict(&[note(), none("", NoWords::Wrong("5 texels".to_owned()))]),
        "wrong: 5 texels; c: at 0x10"
    );
    assert_eq!(verdict(&[note(), note()]), "c: at 0x10; c: at 0x10");
}

/// The faults a test host's driver is known to have: the check that shows one, what the GPU's line
/// holds on such a host, and what the check's line ends in there. A user's line says them as any
/// other. One that turns right fails the test below until it leaves the list, so none outlives its
/// fault.
const KNOWN: [(&str, [&str; 2], &str); 1] = [(
    "compute-store-after-branches",
    ["(10de:1e87)", "driver 620.85.02"],
    // Both ways with mixed bits are wrong: one that turns right would stand here too.
    "; right: colours, colours in a loop",
)];

/// Every check on the host's device: it is right or says why it did not run, and one altered word
/// of any of its answers turns its line to `wrong`, naming the word: of its halves, one that is a
/// NaN, or twice or half of its number. A `driver-` check may be
/// wrong: it shows the driver as it is, which the library's own shaders are kept from. So may one in
/// [`KNOWN`], as it says there.
#[test]
fn on_rt_every_check_is_right_and_one_altered_word_shows() {
    let platform = crate::rt_test_end::platform();
    let gpu = Gpu::open(&platform).expect("the test host's device");
    let mut wrong = Vec::new();
    for Check { name, run } in checks() {
        let reads = match run(&gpu) {
            Ok(reads) => reads,
            Err(why) => vec![Read::none("", why)],
        };
        let said = verdict(&reads);
        println!("{name}: {said}");
        assert!(!gpu.lost(), "{name}: the device was lost: {said}");
        if name.starts_with("driver-") {
            continue;
        }
        let known = KNOWN
            .iter()
            .find(|(check, on, _)| *check == name && on.iter().all(|on| gpu.names().contains(on)));
        if let Some((_, _, fault)) = known {
            assert!(
                said.starts_with("wrong") && said.ends_with(fault),
                "{name}: no longer the fault KNOWN has of this GPU: {said}"
            );
            continue;
        }
        if said.starts_with("wrong") {
            wrong.push(name);
            continue;
        }
        for mut read in reads {
            let Ok(words) = &mut read.words else {
                continue;
            };
            assert!(!words.got.is_empty(), "{name}: {} read nothing", read.way);
            // A word past the first, so that its place is the line's own; and a half's number
            // large enough that twice it is not near it.
            let total = words.got.len();
            let at = (total * 2 / 3..total)
                .find(|&at| match &words.expected {
                    Expected::Exactly(_) => true,
                    Expected::Halves(halves) => halves[at].number.abs() > 0.25,
                })
                .expect("an answer that a fault shows in");
            let was = words.got[at];
            let faults: Vec<(u32, String)> = match &words.expected {
                Expected::Exactly(_) => {
                    let got = was ^ 1;
                    vec![(got, format!("expected {was:#010x}, got {got:#010x}"))]
                }
                Expected::Halves(halves) => {
                    let number = format!("expected {:.6} within", halves[at].number);
                    // The exponent's lowest bit doubles a number or halves it.
                    [0x7e00, was ^ 0x400]
                        .map(|got| (got, number.clone()))
                        .into()
                }
            };
            for (got, says) in faults {
                read.words.as_mut().expect("read above").got[at] = got;
                let line = verdict(std::slice::from_ref(&read));
                let expected = format!("1 of {total} ");
                assert!(
                    line.starts_with("wrong")
                        && line.contains(&expected)
                        && line.contains(&format!("first at {at}: {says}")),
                    "{name}: {line}"
                );
            }
        }
    }
    assert!(wrong.is_empty(), "wrong on this GPU: {wrong:?}");
}

/// The whole run writes a line a check, each with its name first, and ends inside its bound.
#[test]
fn on_rt_a_run_writes_a_line_a_check() {
    let platform = crate::rt_test_end::platform();
    let mut out = Vec::new();
    run_on(&platform, &mut out).expect("a Vec takes every line");
    let out = String::from_utf8(out).expect("the lines are UTF-8");
    let lines: Vec<&str> = out.lines().collect();
    assert!(lines.iter().any(|line| line.starts_with("GPU: ")), "{out}");
    let memory = lines.iter().find(|line| line.starts_with("GPU memory: "));
    let memory = memory.expect("the memory's line");
    assert!(
        memory.contains("heap 0, ") && memory.contains("DEVICE_LOCAL"),
        "{memory}"
    );
    for check in checks() {
        let of = format!("{}: ", check.name);
        let line = lines.iter().find(|line| line.starts_with(&of));
        let line = line.unwrap_or_else(|| panic!("no line of {}: {out}", check.name));
        assert!(line.ends_with(" ms)"), "{line}");
    }
}
