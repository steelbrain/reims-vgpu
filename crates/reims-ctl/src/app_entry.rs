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
//!
//! [`shortcut`] puts one on the person's desktop that starts a VM: the same kind of file on each
//! system, which runs `reims-ctl-gui --start NAME`.

use std::path::{Path, PathBuf};

use anyhow::Context as _;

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

/// Writes the project's icon to `file`, and names it for an entry: an icon every desktop has, where
/// the project's can't be named.
#[cfg(target_os = "linux")]
fn icon_at(file: &Path) -> &str {
    match put(file, ICON).ok().and(file.to_str()) {
        Some(i) if !i.contains(['\n', '\r']) => i,
        _ => "computer",
    }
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
    let icon = icon_at(icon);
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

/// The Info.plist of an app named `name`, of the identifier `id`.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn plist(name: &str, id: &str) -> String {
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
	<string>{id}</string>
	<key>CFBundleName</key>
	<string>{name}</string>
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

/// The app's identifier, by which [`write_app`] knows one that reims-ctl wrote; a VM's shortcut has
/// one that starts with it.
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

/// Writes `app`, the bundle that runs the desktop interface at `gui`, or that has it start the VM
/// `vm`, and says whether it is there now. One that isn't reims-ctl's stays, and so does another
/// install's whose program is still there, unless `take`.
///
/// Its program is a script that becomes the one at `gui`, so an update that replaces that file
/// updates the app too.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn write_app(app: &Path, gui: &Path, vm: Option<&str>, take: bool) -> std::io::Result<bool> {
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
    // A VM's name has no character of the shell's.
    let start = vm.map_or(String::new(), |vm| format!(" --start {vm}"));
    put(
        &program,
        format!("#!/bin/sh\nexec '{quoted}'{start} \"$@\"\n").as_bytes(),
    )?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o755))?;
    }
    let icon = include_bytes!("../../reims-vgpu-window/icon/reims-vgpu-macos-512.png");
    put(&contents.join("Resources/reims-ctl.icns"), &icns(icon))?;
    let plist = match vm {
        // An identifier has no underscore.
        Some(vm) => plist(vm, &format!("{APP_ID}.vm.{}", vm.replace('_', "-"))),
        None => plist("reims-ctl", APP_ID),
    };
    put(&info, plist.as_bytes())?;
    Ok(true)
}

/// Makes `link`, a shortcut to the program at `gui`, and the folder it goes in. One made for that
/// program stays, by the note of it in `made`, so that a run opens no shortcut.
#[cfg(windows)]
fn write_shortcut(link: &Path, gui: &Path, made: &Path) -> std::io::Result<bool> {
    let target = gui.to_string_lossy();
    if link.is_file() && std::fs::read(made).is_ok_and(|m| m == target.as_bytes()) {
        return Ok(true);
    }
    if let Some(dir) = link.parent() {
        std::fs::create_dir_all(dir)?;
    }
    crate::os::write_shortcut(link, gui, "", "Create and start macOS VMs")?;
    put(made, target.as_bytes())?;
    Ok(true)
}

/// Makes `link`, a shortcut that has the program at `gui` start the VM `name`, and says whether it
/// is there now: a shortcut to any other program, and a file that is none, stay as they are.
#[cfg(windows)]
fn write_vm_shortcut(link: &Path, gui: &Path, name: &str) -> std::io::Result<bool> {
    if link.exists() {
        let ours = crate::os::shortcut_target(link).is_ok_and(|t| {
            t.file_name()
                .is_none_or(|n| n.eq_ignore_ascii_case("reims-ctl-gui.exe"))
        });
        if !ours {
            return Ok(false);
        }
    }
    let about = format!("Start the macOS VM {name}");
    crate::os::write_shortcut(link, gui, &format!("--start {name}"), &about)?;
    Ok(true)
}

/// Puts a shortcut on the person's desktop that starts the VM `name`, and gives its file. One that
/// reims-ctl made is written again.
pub fn shortcut(name: &str) -> anyhow::Result<PathBuf> {
    let gui = Programs::here().and_then(|p| p.gui).context(
        "reims-ctl-gui, the program a shortcut opens, is not in the folder that reims-ctl is in",
    )?;
    let file = write_vm(&crate::paths::desktop_dir(), name, &gui)?;
    #[cfg(target_os = "linux")]
    trust(&file);
    Ok(file)
}

/// Writes the shortcut to the VM `name` into `dir`, which runs the desktop interface at `gui`.
fn write_vm(dir: &Path, name: &str, gui: &Path) -> anyhow::Result<PathBuf> {
    crate::vm::check_name(name)?;
    let kind = match std::env::consts::OS {
        "macos" => "app",
        "windows" => "lnk",
        _ => "desktop",
    };
    let file = dir.join(format!("{name}.{kind}"));
    let shown = crate::paths::tilde(&file);
    std::fs::create_dir_all(dir)
        .and_then(|()| write_vm_file(&file, name, gui))
        .with_context(|| format!("could not write {shown}"))?
        .then_some(file)
        .with_context(|| {
            format!("{shown} is there already, and reims-ctl did not make it: move or rename it")
        })
}

/// Writes that file, and says whether it is there now.
fn write_vm_file(file: &Path, name: &str, gui: &Path) -> std::io::Result<bool> {
    #[cfg(target_os = "macos")]
    {
        write_app(file, gui, Some(name), true)
    }
    #[cfg(windows)]
    {
        write_vm_shortcut(file, gui, name)
    }
    #[cfg(target_os = "linux")]
    {
        let icon = crate::paths::data_dir().join("icon.png");
        let made = write(file, gui, vm_text(name, gui, icon_at(&icon)), true)?;
        if made {
            // Desktops ask, or refuse, before they open one that is no program.
            crate::os::set_mode(file, 0o755)?;
        }
        Ok(made)
    }
}

/// The entry that starts the VM `name` by the program at `gui`; None as [`text`] gives none.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn vm_text(name: &str, gui: &Path, icon: &str) -> Option<String> {
    let gui = gui.to_str().filter(|g| !g.contains(['\n', '\r']))?;
    Some(format!(
        "{OURS}: a shortcut that starts a VM.\n\
         [Desktop Entry]\n\
         Type=Application\n\
         Name={name}\n\
         Comment=Start the macOS VM {name}\n\
         Exec={} --start {name}\n\
         Icon={}\n\
         Terminal=false\n",
        exec(gui),
        icon.replace('\\', r"\\"),
    ))
}

/// Tells GNOME's desktop icons and Xfce's that the person made `file`, so that opening it asks
/// nothing: GNOME by a mark, Xfce by the file's SHA-256. Best effort: without, they ask once.
#[cfg(target_os = "linux")]
fn trust(file: &Path) {
    trust_by("gio".as_ref(), file, std::time::Duration::from_secs(5));
}

/// [`trust`], by the `gio` given, which may take up to `limit` for a mark and is asked twice: it
/// asks a service of the desktop's, and one that does not answer has it stop there.
#[cfg(target_os = "linux")]
fn trust_by(gio: &Path, file: &Path, limit: std::time::Duration) {
    use sha2::Digest as _;
    let sum: String = std::fs::read(file)
        .map(sha2::Sha256::digest)
        .unwrap_or_default()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    for (key, value) in [
        ("metadata::trusted", "true"),
        ("metadata::xfce-exe-checksum", &sum),
    ] {
        let mut set = std::process::Command::new(gio);
        set.args(["set".as_ref(), file.as_os_str()])
            .args([key, value]);
        if crate::ask::ask_within(&mut set, limit).is_err() {
            return;
        }
    }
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

/// The app's file in `dir`, and what the person calls that place, which XDG_DATA_HOME moves
/// ([`crate::paths::apps_dir`]).
#[cfg(not(target_os = "linux"))]
fn app(dir: &Path) -> (PathBuf, &'static str) {
    let (name, place) = if cfg!(windows) {
        ("reims-ctl.lnk", "your Start menu")
    } else {
        ("reims-ctl.app", "your Applications folder")
    };
    let moved = std::env::var_os("XDG_DATA_HOME").is_some();
    let place = if moved {
        "the applications folder of XDG_DATA_HOME"
    } else {
        place
    };
    (dir.join(name), place)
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
    write_app(file, gui, None, take)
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

    /// A shortcut is made where the desktop's `gio` never ends, as where the service it asks stands
    /// still: neither mark is waited for past its limit.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_gio_that_never_ends_holds_no_shortcut() {
        let env = crate::testenv::Env::new("entry-gio");
        let asked = env.root.join("asked");
        let script = format!(
            "#!/bin/sh\necho >> {}\nexec sleep 60\n",
            crate::testenv::sh(&asked)
        );
        let gio = crate::testenv::program(&env.root.join("gio"), &script);
        let began = std::time::Instant::now();
        trust_by(&gio, &asked, std::time::Duration::from_secs(2));
        assert!(began.elapsed() < std::time::Duration::from_secs(30));
        // Twice for the first mark, and not for the second.
        assert_eq!(std::fs::read(&asked).unwrap(), b"\n\n");
    }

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
            crate::testenv::program(p, &format!("#!/bin/sh\necho {said} $*\n"));
        }
        let app = env.root.join("Applications/reims-ctl.app");
        // By sh, which reads it: Linux runs no file that a program another test starts meanwhile
        // still holds open for writing.
        let runs_app = |app: &Path| {
            let program = app.join("Contents/MacOS/reims-ctl");
            let out = std::process::Command::new("/bin/sh")
                .arg(program)
                .arg("x")
                .output();
            String::from_utf8(out.unwrap().stdout).unwrap()
        };
        let runs = || runs_app(&app);
        assert!(write_app(&app, &gui, None, false).unwrap());
        assert_eq!(runs(), "gui x\n");
        let icon = std::fs::read(app.join("Contents/Resources/reims-ctl.icns")).unwrap();
        assert_eq!(icon[4..8], (icon.len() as u32).to_be_bytes());
        assert_eq!(&icon[16..20], b"\x89PNG");

        assert!(!write_app(&app, &other, None, false).unwrap());
        assert_eq!(runs(), "gui x\n");
        assert!(write_app(&app, &other, None, true).unwrap());
        assert_eq!(runs(), "other x\n");
        std::fs::remove_file(&other).unwrap();
        assert!(write_app(&app, &gui, None, false).unwrap());
        assert_eq!(runs(), "gui x\n");

        std::fs::write(app.join("Contents/Info.plist"), "the user's own").unwrap();
        assert!(!write_app(&app, &gui, None, true).unwrap());

        // A VM's shortcut has it start that VM, and is an app of its own to macOS.
        let vm = env.root.join("Desktop/my_mac.app");
        assert!(write_app(&vm, &gui, Some("my_mac"), true).unwrap());
        assert_eq!(runs_app(&vm), "gui --start my_mac x\n");
        let info = std::fs::read_to_string(vm.join("Contents/Info.plist")).unwrap();
        for said in [
            "<string>com.reims-vgpu.reims-ctl.vm.my-mac</string>",
            "<string>my_mac</string>",
        ] {
            assert!(info.contains(said), "{info}");
        }
    }

    /// The Mac's app and a VM's shortcut say why a VM asks for the microphone, the camera and a
    /// folder. macOS asks in the name of the app a VM was started from, and ends a program that
    /// records with no such text in its app, which is the VM.
    #[cfg(unix)]
    #[test]
    fn the_app_says_why_a_vm_asks_for_the_microphone_and_the_camera() {
        let env = crate::testenv::Env::new("app-usage");
        let gui = env.root.join("gui");
        std::fs::write(&gui, "").unwrap();
        for (app, vm) in [("reims-ctl.app", None), ("mac.app", Some("mac"))] {
            let app = env.root.join(app);
            assert!(write_app(&app, &gui, vm, false).unwrap());
            let info = std::fs::read(app.join("Contents/Info.plist")).unwrap();
            let info: plist::Dictionary = plist::from_bytes(&info).unwrap();
            for key in [
                "NSMicrophoneUsageDescription",
                "NSCameraUsageDescription",
                "NSLocalNetworkUsageDescription",
                "NSDownloadsFolderUsageDescription",
                "NSRemovableVolumesUsageDescription",
            ] {
                let text = info.get(key).and_then(|v| v.as_string());
                assert!(text.is_some_and(|t| !t.is_empty()), "{key} in {app:?}");
            }
        }
    }

    /// A VM's entry on the desktop starts it with no terminal.
    #[test]
    fn a_vms_entry_starts_it() {
        let text = vm_text("my.mac", Path::new("/a b/reims-ctl-gui"), "/i.png").unwrap();
        let (first, entry) = text.split_once('\n').unwrap();
        assert!(first.starts_with(OURS), "{first}");
        assert_eq!(
            entry,
            "[Desktop Entry]\nType=Application\nName=my.mac\n\
             Comment=Start the macOS VM my.mac\n\
             Exec=\"/a b/reims-ctl-gui\" --start my.mac\nIcon=/i.png\nTerminal=false\n"
        );
    }

    /// This system's shortcut is made in a desktop that is not there yet, is made again, and
    /// leaves a file that reims-ctl did not make as it is; a name that no VM has makes none.
    #[test]
    fn a_shortcut_is_made_again_but_over_no_file_of_the_persons() {
        let env = crate::testenv::Env::new("vm-shortcut");
        let dir = env.root.join("My Desktop");
        let gui = env
            .root
            .join(format!("reims-ctl-gui{}", std::env::consts::EXE_SUFFIX));
        std::fs::write(&gui, "").unwrap();
        let file = write_vm(&dir, "tahoe", &gui).unwrap();
        assert!(file.exists() && file.starts_with(&dir));
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&file).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o755);
        }
        assert_eq!(write_vm(&dir, "tahoe", &gui).unwrap(), file);
        assert!(write_vm(&dir, "../tahoe", &gui).is_err());

        #[cfg(not(windows))]
        {
            let theirs = match file.is_dir() {
                true => file.join("Contents/Info.plist"),
                false => file.clone(),
            };
            std::fs::write(&theirs, "theirs").unwrap();
            let refused = write_vm(&dir, "tahoe", &gui).unwrap_err().to_string();
            assert!(refused.contains("reims-ctl did not make it"), "{refused}");
            assert_eq!(std::fs::read_to_string(&theirs).unwrap(), "theirs");
        }
        #[cfg(windows)]
        {
            // A shortcut's file holds its arguments and what it says as UTF-16.
            let made = std::fs::read(&file).unwrap();
            for said in ["--start tahoe", "Start the macOS VM tahoe"] {
                let said: Vec<u8> = said.encode_utf16().flat_map(u16::to_le_bytes).collect();
                assert!(made.windows(said.len()).any(|w| w == said));
            }

            let link = dir.join("other.lnk");
            crate::os::write_shortcut(&link, &env.root.join("theirs.exe"), "", "").unwrap();
            let before = std::fs::read(&link).unwrap();
            let refused = write_vm(&dir, "other", &gui).unwrap_err().to_string();
            assert!(refused.contains("reims-ctl did not make it"), "{refused}");
            assert_eq!(std::fs::read(&link).unwrap(), before);
            std::fs::write(&link, "no shortcut").unwrap();
            assert!(write_vm(&dir, "other", &gui).is_err());
            assert_eq!(std::fs::read(&link).unwrap(), b"no shortcut");
        }
    }

    /// The Start menu's shortcut is made where its folder is not there yet, as in a new install
    /// that XDG_DATA_HOME moves, and for a program whose path has letters that no code page of
    /// Windows holds together; it follows the install to another folder; and where it can't be
    /// made, the error says why.
    #[cfg(windows)]
    #[test]
    fn the_start_menu_has_reims_ctl_wherever_it_is() {
        let env = crate::testenv::Env::new("start-menu");
        let made = env.root.join("data/shortcut.txt");
        for name in ["José's größte", "新しい フォルダー", "Иван 🙂"] {
            let gui = env.root.join(name).join("bin").join("reims-ctl-gui.exe");
            std::fs::create_dir_all(gui.parent().unwrap()).unwrap();
            std::fs::write(&gui, "").unwrap();
            for menu in ["menu".to_owned(), format!("menu of {name}")] {
                let link = app(&env.root.join(menu)).0;
                assert!(write_shortcut(&link, &gui, &made).unwrap(), "{name}");
                assert_eq!(crate::os::shortcut_target(&link).unwrap(), gui);
            }
        }
        let gui = env.root.join("reims-ctl-gui.exe");
        let link = env.root.join("a folder.lnk");
        std::fs::create_dir(&link).unwrap();
        let e = write_shortcut(&link, &gui, &made).unwrap_err().to_string();
        assert!(e.contains("(os error ") || e.contains("0x8"), "{e}");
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
