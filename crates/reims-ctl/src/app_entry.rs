//! On Linux, the app entry of reims-ctl's interface, `reims-vgpu.desktop` in the user's own
//! `applications` directory: GNOME's and KDE's menus find reims-ctl by it, which it opens in a
//! terminal. It is named for the app ID of the VMs' windows (`SDL_APP_ID`, reims-vgpu-window's
//! `sdl_thread/ui.rs`), as a desktop finds a window's app by that name: GNOME keeps the person's
//! answer to "Allow inhibiting shortcuts" for the app it names, where it asks a window of no app
//! at every focus.
//!
//! scripts/install-ctl.sh's last step writes it (`__record-install`), and so does a reims-ctl
//! unpacked from a release archive, which nothing installs, at a run where it is missing or old
//! ([`keep`]). A system's package has one of its own. It names reims-ctl in `TryExec` too, so the
//! desktop shows it no longer once that file is deleted, as with an archive's folder.
//!
//! Its first line marks one reims-ctl wrote; one without it is the user's, and stays as it is.

use std::path::Path;

/// The first line's start, by which reims-ctl knows an entry it wrote, one of the installs before
/// 2026-12-24 among them.
const OURS: &str = "# Written by reims-ctl";

/// The entry of the reims-ctl at `bin`; None where no entry can name that path: one not UTF-8, or
/// with a line's end in it.
fn text(bin: &Path) -> Option<String> {
    let bin = bin.to_str().filter(|b| !b.contains(['\n', '\r']))?;
    Some(format!(
        "{OURS}, which writes it again where it is missing or old. To keep changes of your own, \
         delete this line.\n\
         [Desktop Entry]\n\
         Type=Application\n\
         Name=reims-ctl\n\
         Comment=Create and start macOS VMs\n\
         Exec={}\n\
         TryExec={}\n\
         Icon=computer\n\
         Terminal=true\n\
         Categories=System;\n\
         StartupWMClass=reims-vgpu\n",
        exec(bin),
        bin.replace('\\', r"\\"),
    ))
}

/// `path` as an entry's `Exec` runs it: as it is where it holds none of the characters the
/// Desktop Entry Specification reserves, else in double quotes, with a quote, backquote, dollar
/// sign or backslash escaped by a backslash, each backslash doubled for the file's own string
/// escapes, and a percent sign doubled, which would be a field code.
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

/// Whether the entry `old` is for the reims-ctl at `bin` to write over: one reims-ctl wrote,
/// that names it, or names one that is gone.
fn is_for(old: &str, bin: &Path) -> bool {
    let named = old.lines().find_map(|l| l.strip_prefix("TryExec="));
    old.starts_with(OURS)
        && named.is_some_and(|n| {
            let named = n.replace(r"\\", r"\");
            Path::new(&named) == bin || !Path::new(&named).exists()
        })
}

/// Writes the entry of the reims-ctl at `bin` to `file`, where it holds another, and says whether
/// it is there now. An entry that isn't reims-ctl's stays, and so does another install's that is
/// still there, unless `take`.
fn write(file: &Path, bin: &Path, take: bool) -> std::io::Result<bool> {
    let Some(new) = text(bin) else {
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

/// Writes the entry of the reims-ctl an install put here, over another install's too, and says
/// what became of it. An error ends no install: reims-ctl works without the entry.
#[cfg(target_os = "linux")]
pub fn install() {
    use crate::paths::{app_entry_file, tilde};
    let Some(bin) = crate::install::this_exe() else {
        return;
    };
    let file = app_entry_file();
    match write(&file, &bin, true) {
        Ok(true) => println!(
            "==> reims-ctl is in your desktop's menu of apps, by {}",
            tilde(&file)
        ),
        Ok(false) => eprintln!(
            "warning: {} is not one reims-ctl wrote, so it stays as it is: your desktop takes it \
             as the app of the VMs' windows",
            tilde(&file)
        ),
        Err(e) => eprintln!(
            "warning: could not write {} ({e}), so reims-ctl is not in your desktop's menu of \
             apps, and GNOME asks at each focus of a VM's window whether it may take the shell's \
             shortcuts",
            tilde(&file)
        ),
    }
}

/// Writes the entry of this reims-ctl where it was unpacked from a release archive and the entry
/// is missing or old. It says nothing, as it runs with each command, and a failed one is tried
/// again with the next.
#[cfg(target_os = "linux")]
pub fn keep() {
    let Some(bin) = crate::install::this_exe() else {
        return;
    };
    if let Ok(crate::update::Source::Archive(_)) = crate::update::Source::here() {
        let _ = write(&crate::paths::app_entry_file(), &bin, false);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The entry a menu shows, in the Desktop Entry Specification's words.
    #[test]
    fn the_entry_opens_reims_ctl_in_a_terminal() {
        let text = text(Path::new("/home/me/reims-vgpu/bin/reims-ctl")).unwrap();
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

    /// A path with characters the specification reserves is quoted in `Exec`, and only escaped in
    /// `TryExec`, a string; one a line can't hold has no entry.
    #[test]
    fn a_reserved_character_is_quoted() {
        assert_eq!(exec("/a b/c"), r#""/a b/c""#);
        assert_eq!(exec("/é/100%"), r#""/é/100%%""#);
        assert_eq!(exec(r#"/a"b`c$d\e"#), r#""/a\\"b\\`c\\$d\\\\e""#);
        let text = text(Path::new(r"/a\b/100%")).unwrap();
        assert!(text.contains("\nTryExec=/a\\\\b/100%\n"), "{text}");
        assert_eq!(super::text(Path::new("/a\nb")), None);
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
        let own = text(&bin).unwrap();

        assert!(write(&file, &bin, false).unwrap());
        assert_eq!(holds(), own);

        // Its own of an older version, then one whose reims-ctl is gone.
        for old in [
            own.replace("Icon=computer\n", ""),
            text(&env.root.join("gone")).unwrap(),
        ] {
            std::fs::write(&file, old).unwrap();
            assert!(write(&file, &bin, false).unwrap());
            assert_eq!(holds(), own);
        }

        // Another install's that is there, and one of an install that wrote no TryExec.
        for old in [
            text(&other).unwrap(),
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
