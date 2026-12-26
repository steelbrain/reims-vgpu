//! The GPU check's own tests: what a line says of right, wrong and missing words, and every check
//! on the test host's device, right as it is, and wrong by its line with any one word altered.

use super::{Check, NoWords, Read, checks, run_on, verdict};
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
}

/// Every check on the host's device: it is right or says why it did not run, and one altered word
/// of any of its answers turns its line to `wrong`, naming the word. A `driver-` check may be
/// wrong: it shows the driver as it is, which the library's own shaders are kept from. So may the
/// 10-bit stream of 240x240, which some Radeons' driver decodes wrong ([`super::video`]).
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
        if name.starts_with("driver-") || name == "video-hevc-10-bit-240x240" {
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
            // A word past the first, so that its place is the line's own.
            let at = words.got.len() * 2 / 3;
            let was = words.got[at];
            words.got[at] ^= 1;
            let total = words.got.len();
            let line = verdict(std::slice::from_ref(&read));
            let expected = format!(
                "1 of {total} words, first at {at}: expected {was:#010x}, got {:#010x}",
                was ^ 1
            );
            assert!(
                line.starts_with("wrong") && line.contains(&expected),
                "{name}: {line}"
            );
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
    for check in checks() {
        let of = format!("{}: ", check.name);
        let line = lines.iter().find(|line| line.starts_with(&of));
        let line = line.unwrap_or_else(|| panic!("no line of {}: {out}", check.name));
        assert!(line.ends_with(" ms)"), "{line}");
    }
}
