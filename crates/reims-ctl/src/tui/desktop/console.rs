//! A console that nothing shows, for a program of Windows' graphical subsystem. It has none, so
//! each console program it runs (qemu-img, reims-util) would open a window for its own. Windows
//! makes a console without a window for a console program alone (`CREATE_NO_WINDOW`), so one is
//! run, this program attaches to its console, and it ends; the console stays while this program
//! does. A program that this one gives a console of its own, a terminal (terminal.rs), is to use
//! that one: so the hidden one is not this program's standard input and output, which Rust passes
//! on to each program it runs.

use std::os::windows::process::CommandExt;
use std::process::{Command, Stdio};
use std::time::Duration;
use windows_sys::Win32::System::Console::{
    AttachConsole, STD_ERROR_HANDLE, STD_INPUT_HANDLE, STD_OUTPUT_HANDLE, SetStdHandle,
};
use windows_sys::Win32::System::Threading::CREATE_NO_WINDOW;

/// Attaches this program to a console with no window. Where that fails, the programs it runs show
/// theirs for as long as they run, and nothing else is wrong.
pub fn hidden() {
    let shell = std::env::var_os("ComSpec").unwrap_or_else(|| "cmd.exe".into());
    // It reads a line, which never comes: it ends as its stdin closes.
    let Ok(mut holder) = Command::new(shell)
        .args(["/d", "/q", "/c", "set", "/p", "line="])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .creation_flags(CREATE_NO_WINDOW)
        .spawn()
    else {
        return;
    };
    // Its console is there once it has started, some ms after it was made.
    for _ in 0..100 {
        // SAFETY: takes a process's id, and answers with an error where it has no console.
        if unsafe { AttachConsole(holder.id()) } != 0 {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    for std in [STD_INPUT_HANDLE, STD_OUTPUT_HANDLE, STD_ERROR_HANDLE] {
        // SAFETY: sets this process's own, to none, before the window or any thread is there.
        unsafe { SetStdHandle(std, std::ptr::null_mut()) };
    }
    drop(holder.stdin.take());
    crate::ask::end_within(&mut holder, Duration::from_secs(1));
}
