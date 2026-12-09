//! The checks of a window that keeps a shape that need the process's main thread
//! (`reims_vgpu_window::shape_checks`, macOS's AppKit), which no test of the test harness runs on:
//! this test is a harness of its own (`harness = false`), whose `main` runs each check on the main
//! thread. It answers the harness's list protocol as cargo-nextest asks it (`--list --format
//! terse`: a `name: test` line a check, none with `--ignored`), and runs the checks named
//! (`--exact NAME`, or a part of a name), or every check where none is named. Off macOS it has
//! none.

use std::process::ExitCode;

/// A check: its name, and what it answers.
type Check = (&'static str, fn() -> Result<String, String>);

/// The checks of this OS.
#[cfg(target_os = "macos")]
fn checks() -> Vec<Check> {
    use reims_vgpu_window::shape_checks as c;
    let appkit: [Check; 2] = [
        (
            "appkit_drag_takes_whole_steps",
            c::appkit_drag_takes_whole_steps,
        ),
        (
            "appkit_system_size_shows_the_largest_steps_centred",
            c::appkit_system_size_shows_the_largest_steps_centred,
        ),
    ];
    #[cfg(feature = "macos-sdl")]
    let sdl: [Check; 1] = [(
        "sdl_live_resize_end_takes_the_next_smaller_steps",
        c::sdl_live_resize_end_takes_the_next_smaller_steps,
    )];
    #[cfg(not(feature = "macos-sdl"))]
    let sdl: [Check; 0] = [];
    appkit.into_iter().chain(sdl).collect()
}

/// The checks of this OS: none.
#[cfg(not(target_os = "macos"))]
fn checks() -> Vec<Check> {
    Vec::new()
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let has = |flag: &str| args.iter().any(|a| a == flag);
    let checks = checks();
    if has("--list") {
        if !has("--ignored") {
            for (name, _) in &checks {
                println!("{name}: test");
            }
        }
        return ExitCode::SUCCESS;
    }
    if has("--ignored") {
        return ExitCode::SUCCESS;
    }
    let exact = has("--exact");
    let mut takes_value = false;
    let named: Vec<&str> = args
        .iter()
        .filter(|a| {
            let value = takes_value;
            takes_value = matches!(a.as_str(), "--format" | "--test-threads" | "--color");
            !value && !a.starts_with('-')
        })
        .map(String::as_str)
        .collect();
    let chosen = checks.iter().filter(|(name, _)| {
        named.is_empty()
            || named
                .iter()
                .any(|n| if exact { name == n } else { name.contains(n) })
    });
    let mut failed = 0;
    let mut ran = 0;
    for (name, check) in chosen {
        ran += 1;
        match check() {
            Ok(what) => println!("test {name} ... ok: {what}"),
            Err(why) => {
                println!("test {name} ... FAILED: {why}");
                failed += 1;
            }
        }
    }
    println!("test result: {ran} run, {failed} failed");
    if failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
