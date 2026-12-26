//! The tests of `scripts/internal/land.py`, which lands finished branches, `dispatch.sh`, which sends
//! its jobs, and `dev-env.sh`, which their builds run in: `land_test.py`, `dispatch_test.py` and
//! `dev_env_test.py` beside them.

use std::{io, process::Command};

use crate::util::repo_root;

/// What `--checked` leaves out of a landing holds for the tree that is pushed: another landing that
/// comes first has the cheap checks run again.
#[test]
fn a_landing_checks_the_tree_it_pushes() -> io::Result<()> {
    passes("land_test.py")
}

/// A job that asks for no GPU is shown none, and none is sent to a card that no job may touch.
#[test]
fn a_job_is_shown_the_cards_it_asked_for() -> io::Result<()> {
    passes("dispatch_test.py")
}

/// A job that has a home of its own builds through the machine's one store of kache.
#[test]
fn a_build_keeps_to_the_machines_store() -> io::Result<()> {
    passes("dev_env_test.py")
}

/// The Python test `name` of the scripts passes.
fn passes(name: &str) -> io::Result<()> {
    let test = repo_root().join("scripts/internal").join(name);
    let ran = Command::new("python3").arg("-I").arg(test).output()?;
    assert!(
        ran.status.success(),
        "{}",
        String::from_utf8_lossy(&ran.stderr)
    );
    Ok(())
}
