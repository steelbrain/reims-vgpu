//! Where reims-ctl keeps things, the same on macOS and Linux (the XDG layout), so the paths
//! carry no spaces and a printed QEMU command reads the same on both:
//! - `$XDG_CONFIG_HOME/reims-ctl` (`~/.config/reims-ctl`): `vms.toml`, the VMs this user has,
//!   each by its name and directory;
//! - `$XDG_DATA_HOME/reims-ctl` (`~/.local/share/reims-ctl`): `vms/<name>`, the default home of
//!   a new VM, `qemu/<build>`, the QEMU builds, `qemu/current` naming the newest,
//!   `install.toml`, what scripts/install-ctl.sh installed there (install.rs), and `installers`,
//!   the macOS installers reims-util downloaded, which VMs use in place;
//! - `$XDG_CACHE_HOME/reims-ctl` (`~/.cache/reims-ctl`): builds, scripts/install-ctl.sh's and
//!   reims-util's (reims_util.rs);
//! - the runtime directory, for a QMP socket whose path in the VM's directory would be too long
//!   for a Unix socket, or whose VM is on a file system that holds none, as an exFAT drive's:
//!   `$XDG_RUNTIME_DIR/reims-ctl`, else `$TMPDIR/reims-ctl-<uid>`; where even
//!   a short socket name does not fit there, `/tmp/reims-ctl-<uid>` (`short_runtime_dir`).
//!
//! `REIMS_CTL_CONFIG_DIR` and `REIMS_CTL_DATA_DIR` replace the first two (tests use them).
//!
//! On Windows the layout is the same, in the user's profile (`%USERPROFILE%`), and the runtime
//! directory is `reims-ctl\run` in the user's local application data (`%LOCALAPPDATA%`), which holds
//! every VM's QMP socket, whatever drive the VM is on (`vm::qmp_socket_outside`), and not in the
//! temporary directory, which Windows and cleaning programs empty of old files while a VM runs;
//! `reims-ctl` in `%TEMP%` is the short one, for a socket the first has no room for. A path too
//! long for a socket in both is refused at a start (`vm::check_socket_path`). Paths there are
//! in Windows' own form, `\` between their parts: those reims-ctl makes, those a variable above
//! or the user gives it ([`native`]), and those it prints with the home as `~` ([`tilde`]).

use reims_restore::sys::steps;
use std::path::{Path, PathBuf};

#[cfg(unix)]
pub fn home() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/"))
}

/// The user's profile: `%USERPROFILE%`, which a shell's `HOME` (MSYS2's, Git's) does not replace,
/// so reims-ctl finds the same files from every shell.
#[cfg(windows)]
pub fn home() -> PathBuf {
    std::env::var_os("USERPROFILE")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("\\"))
}

/// `p` in the host's own form: on Windows with `\` for each `/` between its parts, as a path a
/// user or a Unix-like shell gives (`C:/vms`) has them, which a part joined to it would print
/// after a `\`; elsewhere as it is.
pub fn native(p: PathBuf) -> PathBuf {
    if cfg!(windows) {
        p.components().collect()
    } else {
        p
    }
}

/// The directory the XDG variable `var` names where it is absolute, else `fallback`'s parts in
/// the home.
fn xdg(var: &str, fallback: &[&str]) -> PathBuf {
    match std::env::var_os(var) {
        Some(v) if Path::new(&v).is_absolute() => native(PathBuf::from(v)),
        _ => fallback.iter().fold(home(), |p, part| p.join(part)),
    }
}

pub fn config_dir() -> PathBuf {
    match std::env::var_os("REIMS_CTL_CONFIG_DIR") {
        Some(v) => native(PathBuf::from(v)),
        None => xdg("XDG_CONFIG_HOME", &[".config"]).join("reims-ctl"),
    }
}

pub fn data_dir() -> PathBuf {
    match std::env::var_os("REIMS_CTL_DATA_DIR") {
        Some(v) => native(PathBuf::from(v)),
        None => xdg("XDG_DATA_HOME", &[".local", "share"]).join("reims-ctl"),
    }
}

/// Where the system finds the user's own apps (app_entry.rs): on Linux the desktop entries'
/// directory, on macOS Applications in the home, on Windows the Start menu's Programs. An install
/// that names its data directory by XDG_DATA_HOME has them there on every system.
pub fn apps_dir() -> PathBuf {
    let share: &[&str] = if cfg!(target_os = "linux") {
        &[".local", "share"]
    } else {
        &[]
    };
    if cfg!(target_os = "linux") || std::env::var_os("XDG_DATA_HOME").is_some() {
        return xdg("XDG_DATA_HOME", share).join("applications");
    }
    if cfg!(target_os = "macos") {
        return home().join("Applications");
    }
    #[cfg(windows)]
    if let Some(dir) = crate::os::programs_dir() {
        return dir;
    }
    let roaming = std::env::var_os("APPDATA").map(PathBuf::from);
    let roaming = roaming.unwrap_or_else(|| home().join(r"AppData\Roaming"));
    roaming.join(r"Microsoft\Windows\Start Menu\Programs")
}

pub fn cache_dir() -> PathBuf {
    xdg("XDG_CACHE_HOME", &[".cache"]).join("reims-ctl")
}

pub fn installers_dir() -> PathBuf {
    data_dir().join("installers")
}

pub fn default_vms_dir() -> PathBuf {
    data_dir().join("vms")
}

pub fn qemu_root() -> PathBuf {
    data_dir().join("qemu")
}

pub fn registry_file() -> PathBuf {
    config_dir().join("vms.toml")
}

/// The install's record, beside the QEMU builds it names (install.rs).
pub fn install_file() -> PathBuf {
    data_dir().join("install.toml")
}

/// Where a reims-ctl before 2026-11-18 kept the install's record: the config directory.
pub fn config_install_file() -> PathBuf {
    config_dir().join("install.toml")
}

#[cfg(unix)]
pub fn runtime_dir() -> PathBuf {
    if let Some(v) = std::env::var_os("XDG_RUNTIME_DIR").filter(|v| Path::new(v).is_absolute()) {
        return PathBuf::from(v).join("reims-ctl");
    }
    let tmp = std::env::var_os("TMPDIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp"));
    tmp.join(format!("reims-ctl-{}", crate::os::uid()))
}

/// The runtime directory for a socket that a long `$XDG_RUNTIME_DIR` or `$TMPDIR` leaves no
/// room for: `/tmp/reims-ctl-<uid>`, at most 46 bytes with its socket's name.
#[cfg(unix)]
pub fn short_runtime_dir() -> PathBuf {
    PathBuf::from(format!("/tmp/reims-ctl-{}", crate::os::uid()))
}

/// [`windows_runtime_dir`] of the user's own directories.
#[cfg(windows)]
pub fn runtime_dir() -> PathBuf {
    let local = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .unwrap_or_else(|| home().join("AppData").join("Local"));
    windows_runtime_dir(&local, &short_runtime_dir())
}

/// The runtime directory on Windows: `reims-ctl\run` in `local`, `%LOCALAPPDATA%`. A cleaner of
/// temporary files (Storage Sense, Disk Cleanup) can delete a running VM's socket in `%TEMP%`,
/// `temp`'s place, as nothing holds a socket's file open; nothing cleans this one. `temp` where it
/// alone is in ASCII, as Windows can spell a user's folder with other letters in its short form
/// there: QEMU takes its arguments in Windows' code page and Winsock a socket's path as UTF-8, so
/// only ASCII names one file to both.
#[cfg(any(windows, test))]
fn windows_runtime_dir(local: &Path, temp: &Path) -> PathBuf {
    let ascii = |p: &Path| p.as_os_str().as_encoded_bytes().is_ascii();
    if ascii(temp) && !ascii(local) {
        temp.to_path_buf()
    } else {
        local.join("reims-ctl").join("run")
    }
}

/// `reims-ctl` in the user's own temporary directory, `%TEMP%`, which a user can point at a
/// shorter path; where a reims-ctl before 2026-12-24 put every VM's socket.
#[cfg(windows)]
pub fn short_runtime_dir() -> PathBuf {
    std::env::temp_dir().join("reims-ctl")
}

/// Where a bug report's zip and a screenshot go: `$XDG_DOWNLOAD_DIR`, else the folder that Windows
/// has for downloads, which a person can move, or a Linux desktop's own settings name, in the
/// person's language, else `~/Downloads`, else the home. A folder that is not there is passed over.
pub fn downloads_dir() -> PathBuf {
    if let Some(v) = std::env::var_os("XDG_DOWNLOAD_DIR").filter(|v| Path::new(v).is_absolute()) {
        return native(PathBuf::from(v));
    }
    #[cfg(windows)]
    let named = crate::os::downloads_dir();
    #[cfg(target_os = "linux")]
    let named = user_dir("XDG_DOWNLOAD_DIR");
    #[cfg(any(target_os = "linux", windows))]
    if let Some(dir) = named.filter(|d| d.is_dir()) {
        return dir;
    }
    let d = home().join("Downloads");
    if d.is_dir() { d } else { home() }
}

/// The person's desktop, where a VM's shortcut goes (app_entry.rs): `$XDG_DESKTOP_DIR`, else the
/// folder that Windows has for it, which OneDrive can move, or a Linux desktop's own settings name,
/// in the person's language, else `~/Desktop`.
pub fn desktop_dir() -> PathBuf {
    if let Some(v) = std::env::var_os("XDG_DESKTOP_DIR").filter(|v| Path::new(v).is_absolute()) {
        return native(PathBuf::from(v));
    }
    #[cfg(windows)]
    let named = crate::os::desktop_dir();
    #[cfg(target_os = "linux")]
    let named = user_dir("XDG_DESKTOP_DIR");
    #[cfg(any(target_os = "linux", windows))]
    if let Some(dir) = named {
        return dir;
    }
    home().join("Desktop")
}

/// The folder that the person's xdg-user-dirs settings name as `var` ([`named_dir`]).
#[cfg(target_os = "linux")]
fn user_dir(var: &str) -> Option<PathBuf> {
    let dirs = xdg("XDG_CONFIG_HOME", &[".config"]).join("user-dirs.dirs");
    named_dir(
        &std::fs::read_to_string(dirs).unwrap_or_default(),
        var,
        &home(),
    )
}

/// The folder that `dirs` names as `var`, the settings xdg-user-dirs keeps for the home `home`: a
/// line `XDG_DESKTOP_DIR="$HOME/Bureau"`, or with an absolute path. None where it names none, or
/// the home itself, by which it says that there is none.
#[cfg(any(target_os = "linux", all(test, unix)))]
fn named_dir(dirs: &str, var: &str, home: &Path) -> Option<PathBuf> {
    let set = |l: &str| Some(l.trim().strip_prefix(var)?.strip_prefix('=')?.to_string());
    let value = dirs.lines().rev().find_map(set)?;
    let value = value.trim().trim_matches('"').replace('\\', "");
    let dir = match value.strip_prefix("$HOME") {
        Some(rest) => home.join(rest.trim_matches('/')),
        None => PathBuf::from(value),
    };
    (dir.is_absolute() && dir.components().ne(home.components())).then_some(dir)
}

/// `~` and `~/...` expanded (on Windows `~\...` too), the rest as given, in the host's own form
/// ([`native`]).
pub fn expand(p: &str) -> PathBuf {
    let p = p.trim();
    let rest = p
        .strip_prefix("~/")
        .or_else(|| p.strip_prefix("~\\").filter(|_| cfg!(windows)));
    native(if p == "~" {
        home()
    } else if let Some(rest) = rest {
        home().join(rest)
    } else {
        PathBuf::from(p)
    })
}

/// `p`, a path of the command line's, expanded where it starts at the home ([`expand`]), and
/// exactly as given where it does not.
pub fn from_home(p: PathBuf) -> PathBuf {
    match p.to_str() {
        Some(s) if p.starts_with("~") => expand(s),
        _ => p,
    }
}

/// `p` made absolute against the current directory, `~` expanded, without resolving links.
pub fn absolute(p: &str) -> PathBuf {
    let e = expand(p);
    if e.is_absolute() {
        e
    } else {
        std::env::current_dir().map(|d| d.join(&e)).unwrap_or(e)
    }
}

/// `p` with its links resolved, or as it is where it can't be.
pub fn real(p: &Path) -> PathBuf {
    std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf())
}

/// Whether `a` and `b` are one directory: by their paths alone where either is not there, as two
/// on a drive that is not plugged in.
pub fn same_dir(a: &Path, b: &Path) -> bool {
    a == b || steps::canonicalize(a).is_ok_and(|a| steps::canonicalize(b).is_ok_and(|b| a == b))
}

/// The file name of `p`, for display; empty where it has none.
pub fn file_name(p: &Path) -> String {
    p.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// `p`, a path as Windows names it once it is resolved ([`real`]), as people know it: `C:\vms\a`
/// for `\\?\C:\vms\a`, and `\\nas\vms` for `\\?\UNC\nas\vms`. None for any other.
#[cfg(any(windows, test))]
fn usual(p: &str) -> Option<String> {
    let rest = p.strip_prefix(r"\\?\")?;
    if let Some(share) = rest.strip_prefix(r"UNC\") {
        return Some(format!(r"\\{share}"));
    }
    let drive = matches!(rest.as_bytes(), [d, b':', b'\\', ..] if d.is_ascii_alphabetic());
    drive.then(|| rest.to_owned())
}

/// `p` with the home shown as `~`, for display, in the host's own form ([`native`]): `~/a/b`, and
/// on Windows `~\a\b`, without the `\\?\` of a path it resolved (`usual`).
pub fn tilde(p: &Path) -> String {
    let h = home();
    #[cfg(windows)]
    let named = p.to_str().and_then(usual).map(PathBuf::from);
    #[cfg(windows)]
    let p = named.as_deref().unwrap_or(p);
    match p.strip_prefix(&h) {
        Ok(rest) if !h.as_os_str().is_empty() && h != Path::new("/") => {
            if rest.as_os_str().is_empty() {
                "~".into()
            } else {
                format!(
                    "~{}{}",
                    std::path::MAIN_SEPARATOR,
                    native(rest.to_path_buf()).display()
                )
            }
        }
        _ => native(p.to_path_buf()).display().to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_home_changes_no_other_path() {
        assert_eq!(from_home("~/vms/a".into()), home().join("vms/a"));
        assert_eq!(from_home("~".into()), home());
        for other in ["a", " a ", "./~/a", "/a/~/b", "~user/x", "C:/vms/a"] {
            let same = from_home(other.into());
            assert_eq!(same.as_os_str(), other);
        }
    }

    #[test]
    fn expand_takes_the_tilde_only_at_the_start() {
        let h = home();
        assert_eq!(expand("~"), h);
        assert_eq!(expand("~/vms/a"), h.join("vms/a"));
        assert_eq!(expand("/a/~/b"), PathBuf::from("/a/~/b"));
        assert_eq!(expand("~user/x"), PathBuf::from("~user/x"));
    }

    #[test]
    fn tilde_shows_paths_under_home() {
        let h = home();
        assert_eq!(tilde(&h.join("a").join("b")), format!("~{SEP}a{SEP}b"));
        let elsewhere = Path::new(SEP).join("elsewhere").join("x");
        assert_eq!(tilde(&elsewhere), format!("{SEP}elsewhere{SEP}x"));
    }

    use std::path::MAIN_SEPARATOR_STR as SEP;

    /// A path that Windows resolved is shown as people know it.
    #[test]
    fn a_resolved_path_is_shown_as_people_know_it() {
        let shown = |p: &str| usual(p);
        assert_eq!(shown(r"\\?\C:\vms\a").as_deref(), Some(r"C:\vms\a"));
        assert_eq!(shown(r"\\?\UNC\nas\vms").as_deref(), Some(r"\\nas\vms"));
        for other in [r"C:\vms\a", r"\\nas\vms", r"\\?\Volume{1}\a", "/vms/a", "a"] {
            assert_eq!(shown(other), None, "{other}");
        }
        #[cfg(windows)]
        {
            assert_eq!(tilde(Path::new(r"\\?\C:\vms\a")), r"C:\vms\a");
            let resolved = format!(r"\\?\{}\vms", home().display());
            assert_eq!(tilde(Path::new(&resolved)), r"~\vms");
        }
    }

    /// The desktop is the one the person's settings name, in their language.
    #[cfg(unix)]
    #[test]
    fn the_desktop_is_the_one_the_settings_name() {
        let of = |dirs: &str| named_dir(dirs, "XDG_DESKTOP_DIR", Path::new("/home/me"));
        let at = |p: &str| Some(PathBuf::from(p));
        assert_eq!(
            of("# a comment\nXDG_DESKTOP_DIR=\"$HOME/Schreibtisch\"\nXDG_MUSIC_DIR=\"$HOME/M\"\n"),
            at("/home/me/Schreibtisch")
        );
        assert_eq!(of("XDG_DESKTOP_DIR=\"/data/a \\$b\"\n"), at("/data/a $b"));
        for none in ["", "XDG_DESKTOP_DIR=\"$HOME/\"\n", "XDG_DESKTOP_DIR=x\n"] {
            assert_eq!(of(none), None, "{none}");
        }
    }

    /// Downloads go to the folder the person's settings name, in their language, where it is there.
    #[cfg(target_os = "linux")]
    #[test]
    fn downloads_go_where_the_settings_name() {
        let env = crate::testenv::Env::new("named-downloads");
        let folder = env.root.join("T\u{e9}l\u{e9}chargements");
        let settings = format!(
            "XDG_DESKTOP_DIR=\"$HOME/Bureau\"\nXDG_DOWNLOAD_DIR=\"{}\"\n",
            folder.display()
        );
        std::fs::write(env.root.join("user-dirs.dirs"), settings).unwrap();
        env.set("XDG_CONFIG_HOME", &env.root);
        env.set("XDG_DOWNLOAD_DIR", "");
        assert_ne!(downloads_dir(), folder);
        std::fs::create_dir(&folder).unwrap();
        assert_eq!(downloads_dir(), folder);
        // The variable goes before the settings.
        env.set("XDG_DOWNLOAD_DIR", &env.root);
        assert_eq!(downloads_dir(), env.root);
    }

    /// On Windows, the paths reims-ctl makes and prints have `\` alone between their parts:
    /// those of its own directories, a path with `/` a user or a variable gives, and one the home
    /// as `~` starts; and `~\` expands as `~/` does.
    #[cfg(windows)]
    #[test]
    fn windows_paths_have_backslashes_alone() {
        let h = home();
        let shown = |p: &Path| p.display().to_string();
        for p in [
            config_dir(),
            data_dir(),
            cache_dir(),
            qemu_root(),
            default_vms_dir(),
        ] {
            assert!(!shown(&p).contains('/'), "{}", shown(&p));
        }
        assert_eq!(shown(&expand("C:/vms/a")), r"C:\vms\a");
        assert_eq!(shown(&expand("~/vms/a")), format!(r"{}\vms\a", shown(&h)));
        assert_eq!(shown(&expand(r"~\vms\a")), format!(r"{}\vms\a", shown(&h)));
        assert_eq!(
            tilde(&h.join(".local/share").join("reims-ctl")),
            r"~\.local\share\reims-ctl"
        );
        assert_eq!(tilde(Path::new("C:/vms/a")), r"C:\vms\a");
    }

    /// Windows' runtime directory is in the local application data, never in the temporary
    /// directory, which cleaners empty under a running VM; but where only the temporary directory's
    /// path is in ASCII, which alone names one file to QEMU and to Winsock.
    #[test]
    fn windows_runtime_directory_is_outside_the_temporary_one() {
        let at = |local: &str, temp: &str| windows_runtime_dir(Path::new(local), Path::new(temp));
        let run = |local: &str| Path::new(local).join("reims-ctl").join("run");
        let (local, temp) = (
            "/Users/me/AppData/Local",
            "/Users/me/AppData/Local/Temp/reims-ctl",
        );
        assert_eq!(at(local, temp), run(local));
        assert!(!at(local, temp).starts_with(Path::new(temp).parent().unwrap()));
        let (named, short) = (
            "/Users/Jos\u{e9} Mu\u{f1}oz/AppData/Local",
            "/Users/JOSMUO~1/AppData/Local/Temp/reims-ctl",
        );
        assert_eq!(at(named, short), Path::new(short));
        let long = "/Users/Jos\u{e9} Mu\u{f1}oz/AppData/Local/Temp/reims-ctl";
        assert_eq!(at(named, long), run(named));
    }

    /// Elsewhere a path is printed as given, and `~\` is a name like any other.
    #[cfg(unix)]
    #[test]
    fn unix_paths_are_kept_as_given() {
        assert_eq!(native(PathBuf::from("a//b/./c")), PathBuf::from("a//b/./c"));
        assert_eq!(expand(r"~\vms"), PathBuf::from(r"~\vms"));
        assert_eq!(tilde(&home().join(".local/share")), "~/.local/share");
    }
}
