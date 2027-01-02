//! The tests of `scripts/internal/land.py`, which lands finished branches, `dispatch.sh`, which sends
//! its jobs, `tidy_disk.py`, which cleans up after them, `keep_qemu.py`, which keeps the commits of
//! QEMU that branches name, `dev-env.sh`, which their builds run in, `test-archive.sh`, which runs
//! the tests on the cards, `mini-base.sh`, which the Windows ones start from, `windows-tests.sh`,
//! which runs those, `cancel.py`, which ends jobs, and `rootstock_pin.py`, which moves Rootstock's
//! release: `land_test.py`, `dispatch_test.py`, `tidy_disk_test.py`, `keep_qemu_test.py`,
//! `dev_env_test.py`, `test_archive_test.py`, `mini_base_test.py`, `windows_tests_test.py`,
//! `cancel_test.py` and `rootstock_pin_test.py` beside them.

use std::{io, process::Command};

use crate::util::repo_root;

/// What `--checked` leaves out of a landing holds for the tree that is pushed: another landing that
/// comes first has the cheap checks run again.
#[test]
fn a_landing_checks_the_tree_it_pushes() -> io::Result<()> {
    passes("land_test.py")
}

/// A job that asks for no GPU is shown none, none is sent to a card that no job may touch, and one on
/// Windows ends once its GPU hung.
#[test]
fn a_job_is_shown_the_cards_it_asked_for() -> io::Result<()> {
    passes("dispatch_test.py")
}

/// What a build, a job or a landing still needs stays on the disk, and so does what is not ours.
#[test]
fn a_tidied_disk_keeps_what_is_needed() -> io::Result<()> {
    passes("tidy_disk_test.py")
}

/// A commit of QEMU that a branch names outlives the clone it was made in.
#[test]
fn a_named_commit_of_qemu_is_kept() -> io::Result<()> {
    passes("keep_qemu_test.py")
}

/// A job that has a home of its own builds through the machine's one store of kache.
#[test]
fn a_build_keeps_to_the_machines_store() -> io::Result<()> {
    passes("dev_env_test.py")
}

/// No job of the cards' tests asks GitHub for the metal2vulkan it was built with.
#[test]
fn a_cards_tests_have_the_runtimes_source() -> io::Result<()> {
    passes("test_archive_test.py")
}

/// A Windows build that starts from a kept one builds each file again that differs from it, or fails.
#[test]
fn a_seeded_build_is_of_its_own_code() -> io::Result<()> {
    passes("mini_base_test.py")
}

/// Tests that leave files on the Windows machine fail there, and so does a run that cannot look for them.
#[test]
fn a_windows_run_sees_what_its_tests_leave() -> io::Result<()> {
    passes("windows_tests_test.py")
}

/// A lane cancels its own jobs alone, and nothing else here cancels one.
#[test]
fn a_cancelled_job_is_the_callers() -> io::Result<()> {
    passes("cancel_test.py")
}

/// Rootstock's pin moves to a published release alone, whose archive is what its SHA256SUMS says and
/// whose monitor is of our QEMU's version.
#[test]
fn rootstocks_pin_is_a_release_that_goes_with_our_qemu() -> io::Result<()> {
    passes("rootstock_pin_test.py")
}

/// The Python test `name` of the scripts passes.
fn passes(name: &str) -> io::Result<()> {
    let test = repo_root().join("scripts/internal").join(name);
    let ran = Command::new("python3").arg("-I").arg(test).output()?;
    assert!(
        ran.status.success(),
        "{}{}",
        String::from_utf8_lossy(&ran.stdout),
        String::from_utf8_lossy(&ran.stderr)
    );
    Ok(())
}
