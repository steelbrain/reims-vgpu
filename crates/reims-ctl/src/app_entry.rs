//! What puts reims-ctl among the system's apps, for the person whose install it is:
//! - on Linux, entries in the user's own `applications` directory, by which GNOME's and KDE's menus
//!   find an app. `reims-ctl-gui.desktop` opens the desktop interface, where that program is beside
//!   reims-ctl. `reims-vgpu.desktop` opens the terminal interface in a terminal, and no menu shows
//!   it where there is the other. It is named for the app ID of the VMs' windows (`SDL_APP_ID`,
//!   reims-vgpu-window's `sdl_thread/ui.rs`), as a desktop finds a window's app by that name:
//!   GNOME keeps the person's answer to "Allow inhibiting shortcuts" for the app it names, where
//!   it asks a window of no app at every focus;
//! - on macOS, `reims-ctl.app` in the user's own Applications, which runs the desktop interface;
//! - on Windows, a shortcut to it in the user's Start menu.
//!
//! scripts/install-ctl.sh's last step writes them (`__record-install`), and so does a reims-ctl
//! unpacked from a release archive, which nothing installs, at a run where one is missing or old
//! ([`keep`]). A system's package has entries of its own. Each names its program in `TryExec` too,
//! so a desktop shows it no longer once that file is deleted, as with an archive's folder.
//!
//! An entry's first line marks one reims-ctl wrote; one without it is the user's, and stays.

use std::path::{Path, PathBuf};

/// The first line's start, by which reims-ctl knows an entry it wrote, one of the installs before
/// 2026-12-24 among them.
const OURS: &str = "# Written by reims-ctl";

/// The project's icon with rounded corners, a PNG 256 pixels high.
#[cfg(target_os = "linux")]
const ICON: &[u8] = include_bytes!("../../reims-vgpu-window/icon/reims-vgpu-256.png");

/// What an entry opens.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
#[derive(Clone, Copy, PartialEq, Eq)]
enum Opens {
    /// reims-ctl, in a terminal; `hidden` from menus where the desktop interface is there.
    Terminal { hidden: bool },
    /// reims-ctl-gui, in its own window.
    Window,
}

/// The programs of the install that this one is of.
struct Programs {
    #[cfg(target_os = "linux")]
    ctl: PathBuf,
    /// The desktop interface, where it is there.
    gui: Option<PathBuf>,
}

impl Programs {
    fn here() -> Option<Programs> {
        let exe = crate::install::this_exe()?;
        let named =
            |name: &str| exe.with_file_name(format!("{name}{}", std::env::consts::EXE_SUFFIX));
        Some(Programs {
            #[cfg(target_os = "linux")]
            ctl: named("reims-ctl"),
            gui: Some(named("reims-ctl-gui")).filter(|g| g.is_file()),
        })
    }
}

/// Whether the install that this program is of has the desktop interface.
#[cfg(target_os = "linux")]
pub fn has_window() -> bool {
    Programs::here().is_some_and(|p| p.gui.is_some())
}

/// The entry that opens the program at `bin`; None where no entry can name that path: one not
/// UTF-8, or with a line's end in it.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn text(bin: &Path, opens: Opens, icon: &str) -> Option<String> {
    let bin = bin.to_str().filter(|b| !b.contains(['\n', '\r']))?;
    let (terminal, hidden, class) = match opens {
        Opens::Terminal { hidden: true } => (true, "NoDisplay=true\n", "reims-vgpu"),
        Opens::Terminal { hidden: false } => (true, "", "reims-vgpu"),
        Opens::Window => (false, "", "reims-ctl-gui"),
    };
    Some(format!(
        "{OURS}, which writes it again where it is missing or old. To keep changes of your own, \
         delete this line.\n\
         [Desktop Entry]\n\
         Type=Application\n\
         Name=reims-ctl\n\
         Comment=Create and start macOS VMs\n\
         Exec={}\n\
         TryExec={}\n\
         Icon={}\n\
         Terminal={terminal}\n\
         {hidden}\
         Categories=System;\n\
         StartupWMClass={class}\n",
        exec(bin),
        bin.replace('\\', r"\\"),
        icon.replace('\\', r"\\"),
    ))
}

/// `path` as an entry's `Exec` runs it: as it is where it holds none of the characters the
/// Desktop Entry Specification reserves, else in double quotes, with a quote, backquote, dollar
/// sign or backslash escaped by a backslash, each backslash doubled for the file's own string
/// escapes, and a percent sign doubled, which would be a field code.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn exec(path: &str) -> String {
    let plain = |b: u8| b.is_ascii_alphanumeric() || b"/._+-".contains(&b);
    if path.bytes().all(plain) {
        return path.into();
    }
    let mut quoted = String::from("\"");
    for c in path.chars() {
        match c {
            '\\' => quoted.push_str(r"\\\\"),
            '"' | '`' | '$' => {
                quoted.push_str(r"\\");
                quoted.push(c);
            }
            '%' => quoted.push_str("%%"),
            c => quoted.push(c),
        }
    }
    quoted + "\""
}

/// Whether the entry `old` is for the program at `bin` to write over: one reims-ctl wrote, that
/// names it, or names one that is gone.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn is_for(old: &str, bin: &Path) -> bool {
    let named = old.lines().find_map(|l| l.strip_prefix("TryExec="));
    old.starts_with(OURS)
        && named.is_some_and(|n| {
            let named = n.replace(r"\\", r"\");
            Path::new(&named) == bin || !Path::new(&named).exists()
        })
}

/// Writes `new`, the entry of the program at `bin`, to `file`, where it holds another, and says
/// whether it is there now. An entry that isn't reims-ctl's stays, and so does another install's
/// that is still there, unless `take`.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn write(file: &Path, bin: &Path, new: Option<String>, take: bool) -> std::io::Result<bool> {
    let Some(new) = new else {
        return Ok(false);
    };
    match std::fs::read(file) {
        Ok(old) => {
            let old = String::from_utf8_lossy(&old);
            if old == new {
                return Ok(true);
            }
            if !(is_for(&old, bin) || take && old.starts_with(OURS)) {
                return Ok(false);
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            if let Some(dir) = file.parent() {
                std::fs::create_dir_all(dir)?;
            }
        }
        Err(e) => return Err(e),
    }
    crate::record::replace(file, new.as_bytes())?;
    Ok(true)
}

/// Writes `bytes` to `file` where it holds others.
fn put(file: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if std::fs::read(file).is_ok_and(|old| old == bytes) {
        return Ok(());
    }
    if let Some(dir) = file.parent() {
        std::fs::create_dir_all(dir)?;
    }
    crate::record::replace(file, bytes)
}

/// Writes the entries of `programs` into `dir`, and the icon they name to `icon`, and gives each
/// entry's file with what became of it ([`write()`]).
#[cfg(target_os = "linux")]
fn write_all(
    dir: &Path,
    icon: &Path,
    programs: &Programs,
    take: bool,
) -> Vec<(PathBuf, std::io::Result<bool>)> {
    // An icon every desktop has, where the project's can't be named.
    let icon = match put(icon, ICON).ok().and(icon.to_str()) {
        Some(i) if !i.contains(['\n', '\r']) => i,
        _ => "computer",
    };
    let hidden = programs.gui.is_some();
    let mut entries = vec![(
        "reims-vgpu.desktop",
        &programs.ctl,
        Opens::Terminal { hidden },
    )];
    if let Some(gui) = &programs.gui {
        entries.push(("reims-ctl-gui.desktop", gui, Opens::Window));
    }
    let written = |(name, bin, opens): (&str, &PathBuf, Opens)| {
        let file = dir.join(name);
        let done = write(&file, bin, text(bin, opens, icon), take);
        (file, done)
    };
    entries.into_iter().map(written).collect()
}

/// `reims-ctl.app`'s Info.plist.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn plist() -> String {
    let version = crate::release::VERSION;
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>CFBundleExecutable</key>
	<string>reims-ctl</string>
	<key>CFBundleIconFile</key>
	<string>reims-ctl</string>
	<key>CFBundleIdentifier</key>
	<string>{APP_ID}</string>
	<key>CFBundleName</key>
	<string>reims-ctl</string>
	<key>CFBundlePackageType</key>
	<string>APPL</string>
	<key>CFBundleShortVersionString</key>
	<string>{version}</string>
	<key>LSArchitecturePriority</key>
	<array>
		<string>arm64</string>
	</array>
	<key>NSHighResolutionCapable</key>
	<true/>
{USAGE}</dict>
</plist>
"#
    )
}

/// What macOS shows where it asks the person for the microphone, the camera or a folder: it asks in
/// the name of the program that a VM was started from. QEMU's own texts (its qemu-Info.plist), and
/// reims-ctl-gui, whose build script reads them here, holds them too.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
const USAGE: &str = include_str!("app_entry/usage.xml");

/// The app's identifier, by which [`write_app`] knows one that reims-ctl wrote.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
const APP_ID: &str = "com.reims-vgpu.reims-ctl";

/// `png`, 512 pixels high, as an .icns file: its header, and the picture as its one entry.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn icns(png: &[u8]) -> Vec<u8> {
    let len = |n: usize| (n as u32).to_be_bytes();
    let head = [
        b"icns".as_slice(),
        &len(png.len() + 16),
        b"ic09",
        &len(png.len() + 8),
    ];
    [head.concat().as_slice(), png].concat()
}

/// Writes `app`, the bundle that runs the desktop interface at `gui`, and says whether it is
/// there now. One that isn't reims-ctl's stays, and so does another install's whose program is
/// still there, unless `take`.
///
/// Its program is a script that becomes the one at `gui`, so an update that replaces that file
/// updates the app too.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn write_app(app: &Path, gui: &Path, take: bool) -> std::io::Result<bool> {
    let Some(path) = gui.to_str() else {
        return Ok(false);
    };
    let contents = app.join("Contents");
    let info = contents.join("Info.plist");
    let program = contents.join("MacOS/reims-ctl");
    if app.exists() {
        if !std::fs::read_to_string(&info).is_ok_and(|i| i.contains(APP_ID)) {
            return Ok(false);
        }
        let old = std::fs::read_to_string(&program).unwrap_or_default();
        let named = old
            .split_once("exec '")
            .and_then(|(_, rest)| rest.split_once("' \"$@\""))
            .map(|(path, _)| PathBuf::from(path.replace(r"'\''", "'")));
        if !take && named.is_some_and(|n| n != gui && n.exists()) {
            return Ok(false);
        }
    }
    let quoted = path.replace('\'', r"'\''");
    put(
        &program,
        format!("#!/bin/sh\nexec '{quoted}' \"$@\"\n").as_bytes(),
    )?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o755))?;
    }
    let icon = include_bytes!("../../reims-vgpu-window/icon/reims-vgpu-macos-512.png");
    put(&contents.join("Resources/reims-ctl.icns"), &icns(icon))?;
    put(&info, plist().as_bytes())?;
    Ok(true)
}

/// Makes `link`, a shortcut to the program at `gui`, through Windows' own maker of them, and says
/// whether it is there now. One made for that program stays, by the note of it in `made`: a
/// shortcut's own file is not for another program to read.
#[cfg(windows)]
fn write_shortcut(link: &Path, gui: &Path, made: &Path) -> std::io::Result<bool> {
    let target = gui.to_string_lossy();
    if link.is_file() && std::fs::read(made).is_ok_and(|m| m == target.as_bytes()) {
        return Ok(true);
    }
    let root = std::env::var_os("SystemRoot").unwrap_or_else(|| r"C:\Windows".into());
    let shell = Path::new(&root).join(r"System32\WindowsPowerShell\v1.0\powershell.exe");
    // The paths by the environment, where no character of theirs is PowerShell's to read.
    let run = std::process::Command::new(shell)
        .args(["-NoProfile", "-NonInteractive", "-Command"])
        .arg(
            "$ErrorActionPreference = 'Stop'; \
             $s = (New-Object -ComObject WScript.Shell).CreateShortcut($env:REIMS_CTL_LINK); \
             $s.TargetPath = $env:REIMS_CTL_LINK_TO; \
             $s.Description = 'Create and start macOS VMs'; $s.Save()",
        )
        .env("REIMS_CTL_LINK", link)
        .env("REIMS_CTL_LINK_TO", gui)
        .stdin(std::process::Stdio::null())
        .output()?;
    let done = run.status.success() && link.is_file();
    if done {
        put(made, target.as_bytes())?;
    }
    Ok(done)
}

/// Puts the reims-ctl an install put here among the system's apps, over another install's too,
/// and says what became of it. An error ends no install: reims-ctl works without.
pub fn install() {
    use crate::paths::tilde;
    let Some(programs) = Programs::here() else {
        return;
    };
    #[cfg(target_os = "linux")]
    for (file, done) in write_all(
        &crate::paths::apps_dir(),
        &crate::paths::data_dir().join("icon.png"),
        &programs,
        true,
    ) {
        let vms = file.ends_with("reims-vgpu.desktop");
        match done {
            Ok(true) if vms && programs.gui.is_some() => {}
            Ok(true) => println!(
                "==> reims-ctl is in your desktop's menu of apps, by {}",
                tilde(&file)
            ),
            Ok(false) => eprintln!(
                "warning: {} is not one reims-ctl wrote, so it stays as it is{}",
                tilde(&file),
                if vms {
                    ": your desktop takes it as the app of the VMs' windows"
                } else {
                    ""
                }
            ),
            Err(e) => eprintln!(
                "warning: could not write {} ({e}), so {}",
                tilde(&file),
                if vms {
                    "GNOME asks at each focus of a VM's window whether it may take the shell's \
                     shortcuts"
                } else {
                    "reims-ctl is not in your desktop's menu of apps"
                }
            ),
        }
    }
    #[cfg(not(target_os = "linux"))]
    if let Some(gui) = &programs.gui {
        let (file, place) = app(&crate::paths::apps_dir());
        match write_one(&file, gui, true) {
            Ok(true) => println!("==> reims-ctl is in {place}, by {}", tilde(&file)),
            Ok(false) => eprintln!(
                "warning: could not write {}, so reims-ctl is not in {place}: open {}",
                tilde(&file),
                tilde(gui)
            ),
            Err(e) => eprintln!(
                "warning: could not write {} ({e}), so reims-ctl is not in {place}: open {}",
                tilde(&file),
                tilde(gui)
            ),
        }
    }
}

/// The app's file in `dir`, and what the person calls that place.
#[cfg(not(target_os = "linux"))]
fn app(dir: &Path) -> (PathBuf, &'static str) {
    if cfg!(windows) {
        (dir.join("reims-ctl.lnk"), "your Start menu")
    } else {
        (dir.join("reims-ctl.app"), "your Applications folder")
    }
}

/// Writes the app's file: the bundle on macOS, the shortcut on Windows.
#[cfg(not(target_os = "linux"))]
fn write_one(file: &Path, gui: &Path, take: bool) -> std::io::Result<bool> {
    #[cfg(windows)]
    {
        let _ = take;
        write_shortcut(file, gui, &crate::paths::data_dir().join("shortcut.txt"))
    }
    #[cfg(not(windows))]
    write_app(file, gui, take)
}

/// Puts this reims-ctl among the system's apps where it was unpacked from a release archive and
/// is not there, or its entry is old. It says nothing, as it runs with each command, and a failed
/// one is tried again with the next.
pub fn keep() {
    let Ok(crate::update::Source::Archive(_)) = crate::update::Source::here() else {
        return;
    };
    let Some(programs) = Programs::here() else {
        return;
    };
    let dir = crate::paths::apps_dir();
    #[cfg(target_os = "linux")]
    write_all(
        &dir,
        &crate::paths::data_dir().join("icon.png"),
        &programs,
        false,
    );
    #[cfg(not(target_os = "linux"))]
    if let Some(gui) = &programs.gui {
        let _ = write_one(&app(&dir).0, gui, false);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHOWN: Opens = Opens::Terminal { hidden: false };

    /// The entry a menu shows, in the Desktop Entry Specification's words.
    #[test]
    fn the_entry_opens_reims_ctl_in_a_terminal() {
        let bin = Path::new("/home/me/reims-vgpu/bin/reims-ctl");
        let text = text(bin, SHOWN, "computer").unwrap();
        let (first, entry) = text.split_once('\n').unwrap();
        assert!(first.starts_with(OURS), "{first}");
        assert_eq!(
            entry,
            "[Desktop Entry]\nType=Application\nName=reims-ctl\n\
             Comment=Create and start macOS VMs\nExec=/home/me/reims-vgpu/bin/reims-ctl\n\
             TryExec=/home/me/reims-vgpu/bin/reims-ctl\nIcon=computer\nTerminal=true\n\
             Categories=System;\nStartupWMClass=reims-vgpu\n"
        );
    }

    /// With the desktop interface, its entry is the one a menu shows, in no terminal, and the
    /// terminal's stays for the VMs' windows.
    #[test]
    fn the_desktop_interface_takes_the_place_in_the_menu() {
        let gui = text(Path::new("/b/reims-ctl-gui"), Opens::Window, "/i.png").unwrap();
        for line in [
            "Exec=/b/reims-ctl-gui",
            "Icon=/i.png",
            "Terminal=false",
            "StartupWMClass=reims-ctl-gui",
        ] {
            assert!(gui.lines().any(|l| l == line), "{line}: {gui}");
        }
        assert!(!gui.contains("NoDisplay"), "{gui}");
        let hidden = Opens::Terminal { hidden: true };
        let vms = text(Path::new("/b/reims-ctl"), hidden, "/i.png").unwrap();
        for line in [
            "Terminal=true",
            "NoDisplay=true",
            "StartupWMClass=reims-vgpu",
        ] {
            assert!(vms.lines().any(|l| l == line), "{line}: {vms}");
        }
    }

    /// The Mac's app runs the program at a path of any characters, is written again for a
    /// program that moved, and leaves another install's and any other app as they are.
    #[cfg(unix)]
    #[test]
    fn the_app_runs_the_desktop_interface() {
        let env = crate::testenv::Env::new("app-bundle");
        let (gui, other) = (env.root.join("it's a gui"), env.root.join("other"));
        for (p, said) in [(&gui, "gui"), (&other, "other")] {
            crate::testenv::program(p, &format!("#!/bin/sh\necho {said} $1\n"));
        }
        let app = env.root.join("Applications/reims-ctl.app");
        let runs = || {
            let program = app.join("Contents/MacOS/reims-ctl");
            let out = std::process::Command::new(program).arg("x").output();
            String::from_utf8(out.unwrap().stdout).unwrap()
        };
        assert!(write_app(&app, &gui, false).unwrap());
        assert_eq!(runs(), "gui x\n");
        let icon = std::fs::read(app.join("Contents/Resources/reims-ctl.icns")).unwrap();
        assert_eq!(icon[4..8], (icon.len() as u32).to_be_bytes());
        assert_eq!(&icon[16..20], b"\x89PNG");

        assert!(!write_app(&app, &other, false).unwrap());
        assert_eq!(runs(), "gui x\n");
        assert!(write_app(&app, &other, true).unwrap());
        assert_eq!(runs(), "other x\n");
        std::fs::remove_file(&other).unwrap();
        assert!(write_app(&app, &gui, false).unwrap());
        assert_eq!(runs(), "gui x\n");

        std::fs::write(app.join("Contents/Info.plist"), "the user's own").unwrap();
        assert!(!write_app(&app, &gui, true).unwrap());
    }

    /// A path with characters the specification reserves is quoted in `Exec`, and only escaped in
    /// `TryExec`, a string; one a line can't hold has no entry.
    #[test]
    fn a_reserved_character_is_quoted() {
        assert_eq!(exec("/a b/c"), r#""/a b/c""#);
        assert_eq!(exec("/é/100%"), r#""/é/100%%""#);
        assert_eq!(exec(r#"/a"b`c$d\e"#), r#""/a\\"b\\`c\\$d\\\\e""#);
        let text = text(Path::new(r"/a\b/100%"), SHOWN, "computer").unwrap();
        assert!(text.contains("\nTryExec=/a\\\\b/100%\n"), "{text}");
        assert_eq!(super::text(Path::new("/a\nb"), SHOWN, "computer"), None);
    }

    /// A run writes a missing entry and one of an older or deleted reims-ctl, and leaves the
    /// user's own and that of another install, which an install writes over.
    #[test]
    fn only_an_entry_of_this_reims_ctl_or_of_none_is_written_over() {
        let env = crate::testenv::Env::new("app-entry");
        let file = env.root.join("share/applications/reims-vgpu.desktop");
        let (bin, other) = (env.root.join("reims-ctl"), env.root.join("other"));
        std::fs::write(&other, "").unwrap();
        let holds = || std::fs::read_to_string(&file).unwrap();
        let of = |bin: &Path| text(bin, SHOWN, "computer").unwrap();
        let write = |file: &Path, bin: &Path, take| write(file, bin, Some(of(bin)), take);
        let own = of(&bin);

        assert!(write(&file, &bin, false).unwrap());
        assert_eq!(holds(), own);

        // Its own of an older version, then one whose reims-ctl is gone.
        for old in [
            own.replace("Icon=computer\n", ""),
            of(&env.root.join("gone")),
        ] {
            std::fs::write(&file, old).unwrap();
            assert!(write(&file, &bin, false).unwrap());
            assert_eq!(holds(), own);
        }

        // Another install's that is there, and one of an install that wrote no TryExec.
        for old in [
            of(&other),
            "# Written by reims-ctl's install\n[Desktop Entry]\nExec=/x/reims-ctl\n".to_owned(),
        ] {
            std::fs::write(&file, &old).unwrap();
            assert!(!write(&file, &bin, false).unwrap());
            assert_eq!(holds(), old);
            assert!(write(&file, &bin, true).unwrap());
            assert_eq!(holds(), own);
        }

        // The user's.
        let theirs = own.split_once('\n').unwrap().1;
        std::fs::write(&file, theirs).unwrap();
        for take in [false, true] {
            assert!(!write(&file, &bin, take).unwrap());
            assert_eq!(holds(), theirs);
        }
    }
}
