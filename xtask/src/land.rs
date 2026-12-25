//! The test of `scripts/internal/land.py`, which lands finished branches: `land_test.py` beside it.

use std::process::Command;

/// What `--checked` leaves out of a landing holds for the tree that is pushed: another landing that
/// comes first has the cheap checks run again.
#[test]
fn a_landing_checks_the_tree_it_pushes() {
    let test = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../scripts/internal/land_test.py"
    );
    let ran = Command::new("python3").args(["-I", test]).output();
    let ran = ran.expect("python3 runs");
    assert!(
        ran.status.success(),
        "{}",
        String::from_utf8_lossy(&ran.stderr)
    );
}
