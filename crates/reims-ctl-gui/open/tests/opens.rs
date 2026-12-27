//! The program as it is run, with a stand-in for the window's: a shell script, which Windows would
//! not start, and there it would show its message in a box.
#![cfg(unix)]
#![allow(clippy::disallowed_methods, reason = "a test's")]

use std::os::unix::fs::PermissionsExt as _;
use std::process::Command;
use std::time::{Duration, Instant};

/// It starts the window's program in its own folder, and says what to do where that is missing, or
/// that it did not start, without the program's own name.
#[test]
fn it_opens_the_window_or_says_to_extract_the_zip() {
    let top = std::env::temp_dir().join(format!("reims-ctl-opens-{}", std::process::id()));
    let root = top.join("José's größte Dateien");
    std::fs::create_dir_all(root.join("bin")).unwrap();
    let program = root.join("Open Reims vGPU");
    std::fs::copy(env!("CARGO_BIN_EXE_reims-ctl-open"), &program).unwrap();

    let alone = Command::new(&program).output().unwrap();
    assert_eq!(alone.status.code(), Some(1));
    let said = String::from_utf8(alone.stderr).unwrap();
    assert!(said.starts_with("Extract the whole zip first"), "{said}");

    let window = root.join("bin/reims-ctl-gui");
    std::fs::write(&window, "#!/bin/sh\npwd -P > part && mv part ran\n").unwrap();
    std::fs::set_permissions(&window, std::fs::Permissions::from_mode(0o644)).unwrap();
    let refused = Command::new(&program).output().unwrap();
    assert_eq!(refused.status.code(), Some(1));
    let said = String::from_utf8(refused.stderr).unwrap();
    assert!(said.starts_with("Reims vGPU did not start: "), "{said}");
    assert!(!said.contains("reims-ctl"), "{said}");

    std::fs::set_permissions(&window, std::fs::Permissions::from_mode(0o755)).unwrap();
    assert!(Command::new(&program).status().unwrap().success());
    let ran = root.join("bin/ran");
    let start = Instant::now();
    while !ran.is_file() {
        assert!(start.elapsed() < Duration::from_secs(60), "never started");
        std::thread::sleep(Duration::from_millis(5));
    }
    let bin = root.join("bin").canonicalize().unwrap();
    let from = std::fs::read_to_string(&ran).unwrap();
    assert_eq!(from.trim_end(), bin.to_str().unwrap());
    std::fs::remove_dir_all(&top).unwrap();
}
