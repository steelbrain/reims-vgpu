//! Run the real executable so the parser uses the main stack the linker reserved.
use std::process::Command;

#[test]
#[expect(
    clippy::disallowed_methods,
    reason = "nextest bounds the wait for the CLI under test, as in the library tests"
)]
fn clipboard_help_starts_on_the_main_thread() {
    let output = Command::new(env!("CARGO_BIN_EXE_reims-ctl"))
        .args(["clipboard", "--help"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let help = String::from_utf8(output.stdout).unwrap();
    assert!(help.contains(" clipboard <NAME> <SHARING>"));
    assert!(help.contains("on, off"));
}
