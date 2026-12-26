//! `Open Reims vGPU.exe`, at the top of the Windows archive, where someone who has just unpacked it
//! looks: it starts reims-ctl's window, `bin\reims-ctl-gui.exe` beside it, and ends. That program
//! stays in `bin`, where the shortcuts lead and where an update replaces it as it runs; this one
//! has ended by then, so an update puts a new one in its place as it does any other file.
//!
//! The person may not know reims-ctl by its name, so what they see here says Reims vGPU.
//!
//! A person who opens it inside the zip has it alone, in a temporary folder, as Explorer unpacks
//! one file: it says to extract the whole zip.

// No console window.
#![cfg_attr(windows, windows_subsystem = "windows")]

use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

/// What a person is told where the window's program is not in `bin` beside this one.
const ALONE: &str = "Extract the whole zip first: right-click it, choose Extract All, then open \
                     this file again in the new folder, where the files it needs are beside it.";

fn main() -> ExitCode {
    match open() {
        Ok(()) => ExitCode::SUCCESS,
        Err(why) => {
            say(&why);
            ExitCode::FAILURE
        }
    }
}

/// Starts the window of the reims-ctl that this program was unpacked with, in its own folder, as
/// Explorer starts it.
fn open() -> Result<(), String> {
    let here = std::env::current_exe()
        .map_err(|e| format!("Reims vGPU can't tell which folder it is in: {e}"))?;
    let (bin, window) = window_of(&here).ok_or(ALONE)?;
    let started = Command::new(&window).current_dir(bin).spawn();
    let child = started.map_err(|e| format!("Reims vGPU did not start: {e}"))?;
    in_front(child.id());
    Ok(())
}

/// The folder and the path of the window's program, where it is in `bin` beside `here`.
fn window_of(here: &Path) -> Option<(PathBuf, PathBuf)> {
    let bin = here.parent()?.join("bin");
    let window = bin.join(format!("reims-ctl-gui{}", std::env::consts::EXE_SUFFIX));
    window.is_file().then_some((bin, window))
}

/// Lets the process `id` put its window in front, as the person's double-click lets this one.
fn in_front(id: u32) {
    #[cfg(windows)]
    {
        #[link(name = "user32")]
        unsafe extern "system" {
            fn AllowSetForegroundWindow(id: u32) -> i32;
        }
        // SAFETY: it takes a process's number, and refuses one it can't let.
        unsafe { AllowSetForegroundWindow(id) };
    }
    #[cfg(not(windows))]
    let _ = id;
}

/// Shows `why` in a message box, and returns once it is closed.
#[cfg(windows)]
fn say(why: &str) {
    #[link(name = "user32")]
    unsafe extern "system" {
        fn MessageBoxW(owner: *mut (), text: *const u16, title: *const u16, kind: u32) -> i32;
    }
    /// `MB_ICONINFORMATION | MB_SETFOREGROUND`, with OK alone.
    const KIND: u32 = 0x40 | 0x1_0000;
    let wide = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<_>>();
    let (text, title) = (wide(why), wide("Reims vGPU"));
    // SAFETY: both texts end with a zero and live until the call returns; no window owns the box.
    unsafe { MessageBoxW(std::ptr::null_mut(), text.as_ptr(), title.as_ptr(), KIND) };
}

/// The checks of other systems build and run it too.
#[cfg(not(windows))]
fn say(why: &str) {
    eprintln!("{why}");
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The window's program is found beside this one wherever the folder is, one whose name has
    /// spaces and letters outside ASCII among them, and not where only a part was unpacked.
    #[test]
    fn the_window_is_found_from_any_folder() {
        let top = std::env::temp_dir().join(format!("reims-ctl-open-{}", std::process::id()));
        for folder in [
            "reims-vgpu",
            "José's größte Dateien",
            "新しい フォルダー 🙂",
        ] {
            let root = top.join(folder);
            let here = root.join("Open Reims vGPU.exe");
            std::fs::create_dir_all(&root).unwrap();
            assert_eq!(window_of(&here), None, "alone in {folder}");
            let bin = root.join("bin");
            std::fs::create_dir_all(&bin).unwrap();
            assert_eq!(window_of(&here), None, "an empty bin in {folder}");
            let window = bin.join(format!("reims-ctl-gui{}", std::env::consts::EXE_SUFFIX));
            std::fs::write(&window, "").unwrap();
            assert_eq!(window_of(&here), Some((bin, window)), "{folder}");
        }
        std::fs::remove_dir_all(&top).unwrap();
    }

    /// Opened inside the zip, it says in one sentence what to do.
    #[test]
    fn alone_it_says_to_extract_the_zip() {
        assert!(ALONE.starts_with("Extract the whole zip first"), "{ALONE}");
        assert_eq!(ALONE.matches('.').count(), 1, "{ALONE}");
    }
}
