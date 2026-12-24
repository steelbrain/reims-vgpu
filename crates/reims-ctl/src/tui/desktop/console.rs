//! A console that nothing shows, for a program of Windows' graphical subsystem. It has none, so
//! each console program it runs (qemu-img, reims-util) would open a window for its own. Windows
//! makes a console without a window for a console program alone (`CREATE_NO_WINDOW`), so one is
//! run, this program attaches to its console, and it ends; the console stays while this program
//! does.

use std::os::windows::process::CommandExt;
use std::process::{Command, Stdio};
use std::time::Duration;
use windows_sys::Win32::System::Console::AttachConsole;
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
    drop(holder.stdin.take());
    let _ = holder.wait();
}
