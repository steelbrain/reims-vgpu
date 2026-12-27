//! A terminal window of its own for a command of reims-ctl's that asks questions, or shows its
//! work as it goes: an update, which can build for minutes, and the Bluetooth sharing service's
//! install, whose sudo asks for a password.

use anyhow::{Context, Result, bail};
use std::ffi::OsString;
use std::path::PathBuf;
use std::process::Command;

/// The `reims-ctl` beside this program, or the one PATH has.
fn ctl() -> PathBuf {
    let name = format!("reims-ctl{}", std::env::consts::EXE_SUFFIX);
    crate::install::this_exe()
        .map(|exe| exe.with_file_name(&name))
        .filter(|p| p.is_file())
        .unwrap_or_else(|| name.into())
}

/// Runs `reims-ctl` with `args` in a new terminal window, which stays open until the person closes
/// it, and returns once it opened.
pub fn run(args: &[&str]) -> Result<()> {
    if cfg!(test) {
        bail!("no terminal in a test");
    }
    open(&ctl(), args)
}

/// Runs `command`, a `brew install`, in a new terminal window, by Homebrew's own path: a shell may
/// not have it on its PATH.
pub fn brew(command: &str) -> Result<()> {
    if cfg!(test) {
        return Ok(());
    }
    run_line(&format!("{}/bin/{command}", crate::install::HOMEBREW))
}

/// Opens Homebrew's page in the person's browser.
pub fn homebrew_page() -> Result<()> {
    if cfg!(test) {
        return Ok(());
    }
    let ran = crate::ask::ask(Command::new("/usr/bin/open").arg(crate::install::HOMEBREW_PAGE))
        .context("run open")?;
    if !ran.status.success() {
        bail!("no browser opened {}", crate::install::HOMEBREW_PAGE);
    }
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn run_line(line: &str) -> Result<()> {
    bail!("run this on the Mac it is for: {line}")
}

/// The terminals tried, each with what comes before the command: the desktop's own choice first.
#[cfg(any(target_os = "linux", test))]
const TERMINALS: &[(&str, &[&str])] = &[
    ("xdg-terminal-exec", &[]),
    ("foot", &["--title", "reims-ctl"]),
    ("ptyxis", &["--new-window", "--"]),
    ("gnome-terminal", &["--"]),
    ("kgx", &["--"]),
    ("konsole", &["-e"]),
    ("xfce4-terminal", &["-x"]),
    ("alacritty", &["-e"]),
    ("kitty", &[]),
    ("wezterm", &["start", "--"]),
    ("xterm", &["-e"]),
];

/// What a terminal runs: the command its arguments are, then a wait for Enter, so that the last
/// lines can be read.
#[cfg(any(unix, test))]
const HOLD: &str = r#""$0" "$@"; printf '\nPress Enter to close this window. '; read -r _"#;

/// The first of [`TERMINALS`] that `has` finds, with all its arguments to run `ctl` with `args`.
#[cfg(any(target_os = "linux", test))]
fn command(
    ctl: &std::path::Path,
    args: &[&str],
    has: impl Fn(&str) -> bool,
) -> Option<(&'static str, Vec<OsString>)> {
    let (name, before) = TERMINALS.iter().find(|(name, _)| has(name))?;
    let mut all: Vec<OsString> = before.iter().map(OsString::from).collect();
    all.extend(["sh", "-c", HOLD].map(OsString::from));
    all.push(ctl.into());
    all.extend(args.iter().map(OsString::from));
    Some((name, all))
}

#[cfg(target_os = "linux")]
fn open(ctl: &std::path::Path, args: &[&str]) -> Result<()> {
    let path = std::env::var_os("PATH").unwrap_or_default();
    let dirs: Vec<PathBuf> = std::env::split_paths(&path).collect();
    let has = |name: &str| dirs.iter().any(|d| d.join(name).is_file());
    let (name, all) = command(ctl, args, has).context("none is installed that reims-ctl knows")?;
    let mut child = Command::new(name)
        .args(all)
        .spawn()
        .with_context(|| format!("run {name}"))?;
    // Reaped once it closes.
    std::thread::spawn(move || child.wait());
    Ok(())
}

#[cfg(target_os = "macos")]
fn open(ctl: &std::path::Path, args: &[&str]) -> Result<()> {
    let mut line = vec![ctl.to_string_lossy().into_owned()];
    line.extend(args.iter().map(ToString::to_string));
    run_line(&shlex::try_join(line.iter().map(String::as_str)).context("the command's line")?)
}

/// Terminal runs a file whose name ends in `.command`, which removes itself as it starts.
#[cfg(target_os = "macos")]
fn run_line(line: &str) -> Result<()> {
    let file = std::env::temp_dir().join(format!("reims-ctl-{}.command", std::process::id()));
    let hold = HOLD.replacen(r#""$0" "$@""#, line, 1);
    std::fs::write(&file, format!("#!/bin/sh\nrm -f \"$0\"\nclear\n{hold}\n"))
        .with_context(|| format!("write {}", file.display()))?;
    crate::os::set_mode(&file, 0o700)?;
    let mut open = Command::new("/usr/bin/open");
    open.args([OsString::from("-a"), "Terminal".into(), file.into()]);
    let ran = crate::ask::ask(&mut open).context("run open")?;
    if !ran.status.success() {
        bail!("Terminal did not open ({})", ran.status);
    }
    Ok(())
}

/// A console window of its own, in which cmd stays once the command ended.
#[cfg(windows)]
fn open(ctl: &std::path::Path, args: &[&str]) -> Result<()> {
    use std::os::windows::process::CommandExt;
    let shell = std::env::var_os("ComSpec").unwrap_or_else(|| "cmd.exe".into());
    let mut line = OsString::from("/k \"\"");
    line.push(ctl);
    line.push(format!("\" {}\"", args.join(" ")));
    Command::new(shell)
        .raw_arg(line)
        .creation_flags(windows_sys::Win32::System::Threading::CREATE_NEW_CONSOLE)
        .spawn()
        .context("run cmd")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The desktop's own terminal comes first, and the command follows what each takes before it.
    #[test]
    fn a_terminal_runs_the_command_and_waits() {
        let ctl = std::path::Path::new("/opt/a b/reims-ctl");
        let all = |has: &'static str| command(ctl, &["update"], move |n| has.contains(n));
        let (name, args) = all("konsole xterm").unwrap();
        assert_eq!(name, "konsole");
        assert_eq!(args[0], "-e");
        assert_eq!(
            args[1..],
            ["sh", "-c", HOLD, "/opt/a b/reims-ctl", "update"]
        );
        assert_eq!(
            all("foot xdg-terminal-exec").unwrap().0,
            "xdg-terminal-exec"
        );
        assert!(all("").is_none());
    }
}
