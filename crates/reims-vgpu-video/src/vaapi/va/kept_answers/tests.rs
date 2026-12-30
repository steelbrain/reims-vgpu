//! A driver's answers kept from one start to the next, with a stand-in for the driver, which
//! refuses every call: an answer is the file's, or there is none.

use std::path::PathBuf;

use super::super::encoder::{PictureQp, learn_picture_qp as learn};
use super::super::main10_check::Main10;
use super::super::reset::Resets;
use super::*;
use crate::codec::encode::Profile;
use crate::core::runtime::StdRuntime;

/// A display of a new start, which keeps its answers beside `targets`.
fn started(targets: &Path) -> Display {
    let refuses = Resets::asking(Some(Box::new(|| true)), "a stand-in");
    let display = Display::stand_in(refuses, StdRuntime::shared());
    display.keep_answers_in(targets);
    display
}

/// A directory of `test`'s own, and the file of the target checks in it.
fn directory(test: &str) -> (PathBuf, PathBuf) {
    let dir = std::env::temp_dir().join(format!("rvg-kept-answers-{test}-{}", std::process::id()));
    let targets = dir.join("va-targets");
    (dir, targets)
}

/// What one start's checks found, the next one takes, and gives the driver no work for it: a VM
/// brought back from a suspend runs no decoder and no encoder of ours before its guest's.
#[test]
fn a_later_start_runs_no_check_of_ours() {
    let (dir, targets) = directory("later");
    let first = started(&targets);
    assert_eq!(first.kept_or::<Main10>(|| None), None, "nothing is kept");
    assert!(first.decodes_main10_at_every_size(), "nor found");
    let found = first.kept_or(|| Some(Main10::WithAnEvenSide));
    assert_eq!(found, Some(Main10::WithAnEvenSide));
    let found = first.kept_or(|| Some(PictureQp::LastIntra));
    assert_eq!(found, Some(PictureQp::LastIntra));

    let resumed = started(&targets);
    assert!(!resumed.decodes_main10_at_every_size());
    assert_eq!(learn(&resumed, Profile::HevcMain), PictureQp::LastIntra);
    std::fs::remove_dir_all(&dir).expect("removed");
}

/// Another driver, GPU or kernel, another version of the checks, and an answer no check gives,
/// keep nothing.
#[test]
fn an_answer_of_another_driver_or_check_is_not_taken() {
    let (dir, targets) = directory("another");
    let file = targets.with_file_name(NAME);
    keep(&file, "a key", Main10::EverySize).expect("written");
    let kept = |key| read(&file, key).and_then(|lines| find::<Main10>(&lines));
    assert_eq!(kept("a key"), Some(("every-size", Main10::EverySize)));
    assert_eq!(kept("another key"), None);
    assert_eq!(kept("a"), None, "the start of a key");
    let text = std::fs::read_to_string(&file).expect("the file");
    let changed = [
        text.replacen(HEADER, "reims-vgpu va answers 0", 1),
        text.replacen("every-size", "some", 1),
        String::new(),
    ];
    for changed in changed {
        std::fs::write(&file, &changed).expect("written");
        assert_eq!(kept("a key"), None, "{changed}");
    }
    std::fs::remove_dir_all(&dir).expect("removed");
}
