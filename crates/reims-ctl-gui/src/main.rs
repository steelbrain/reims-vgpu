//! `reims-ctl-gui`: opens the window ([`reims_ctl_gui::run`]). `reims-ctl-gui --start VM`, which a
//! VM's shortcut runs, starts that VM.

// A program of its own on Windows, with no console window.
#![cfg_attr(windows, windows_subsystem = "windows")]

fn main() {
    // What reims-ctl runs itself for (its GPU probe, a VM's shutdown lock) it runs this program
    // for here, as the library it is in does: by a command whose name starts with two underscores.
    if std::env::args_os()
        .nth(1)
        .is_some_and(|a| a.to_string_lossy().starts_with("__"))
    {
        return reims_ctl::main();
    }
    if std::env::args_os().nth(1).is_some_and(|a| a == "--version") {
        println!("reims-ctl-gui {}", reims_ctl::desktop::VERSION);
        return;
    }
    let mut args = std::env::args_os().skip(1);
    let vm = match args.next() {
        Some(a) if a == "--start" => match args.next().and_then(|n| n.into_string().ok()) {
            Some(name) => Some(name),
            None => {
                eprintln!("usage: reims-ctl-gui [--start VM]");
                std::process::exit(2);
            }
        },
        _ => None,
    };
    reims_ctl::desktop::hide_consoles();
    #[cfg(target_os = "linux")]
    if let Some(note) = reims_ctl::desktop::window_note() {
        eprintln!("reims-ctl-gui: {note}");
        std::process::exit(1);
    }
    let ran = reims_ctl_gui::run(vm);
    // The window may be gone with work under way, as where the desktop ended.
    reims_ctl::desktop::finish();
    if let Err(e) = ran {
        eprintln!("reims-ctl-gui: {e}");
        std::process::exit(1);
    }
}
